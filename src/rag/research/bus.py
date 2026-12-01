"""Choreography: agents that react to events instead of being called.

No component decides "now run the critic". Each agent subscribes to event
types, does its job when one arrives, and publishes what it produced. The
sequence (plan -> search -> draft -> review -> follow-up -> ...) emerges from
those reactions, the way services in a choreographed saga react to each
other's events.

    EventBus   publish/subscribe, one asyncio task per delivery, a shared
               concurrency limit for LLM work, an append-only event log,
               observers (UI stream, trace file, logs), and the end condition
    Ledger     a shared blackboard of spend and limits; agents *read* it to
               decide for themselves whether another round is allowed

Every event records `caused_by` (the id of the event its publisher was
handling), so the full causal chain of a run can be reconstructed and drawn.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Protocol

log = logging.getLogger("rag.research")

FINISHED = "research.finished"
STALLED = "research.stalled"


@dataclass
class Event:
    type: str
    source: str
    data: dict[str, Any] = field(default_factory=dict)
    round: int = 1
    caused_by: str | None = None
    id: str = field(default_factory=lambda: "e" + uuid.uuid4().hex[:8])
    t: int = 0  # ms since the research run started

    def to_dict(self) -> dict:
        return asdict(self)


class Participant(Protocol):
    name: str

    def wants(self, event: Event) -> bool: ...
    async def handle(self, event: Event) -> None: ...


Observer = Callable[[Event], Awaitable[None]]


class EventBus:
    def __init__(self, concurrency: int = 3, t0: float | None = None):
        self.agents: list[Participant] = []
        self.observers: list[Observer] = []
        self.log: list[Event] = []
        self.t0 = t0 or time.time()
        self._slots = asyncio.Semaphore(max(1, concurrency))
        self._tasks: set[asyncio.Task] = set()
        self._finished = asyncio.Event()
        self.result: Event | None = None

    def subscribe(self, agent: Participant) -> None:
        self.agents.append(agent)

    @contextlib.asynccontextmanager
    async def slot(self):
        """Hold one of the shared LLM slots (caps how many subagents run at once)."""
        async with self._slots:
            yield

    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    async def publish(self, event: Event) -> Event:
        if self.finished:
            log.debug("ignoring %s from %s: research already finished", event.type, event.source)
            return event
        event.t = int((time.time() - self.t0) * 1000)
        self.log.append(event)
        for obs in self.observers:
            try:
                await obs(event)
            except Exception:  # noqa: BLE001 - observers must never break the run
                log.exception("bus observer failed on %s", event.type)
        if event.type == FINISHED:
            self.result = event
            self._finished.set()
            return event
        for agent in self.agents:
            if agent.wants(event):
                task = asyncio.create_task(self._deliver(agent, event), name=f"{agent.name}<-{event.type}")
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        return event

    async def _deliver(self, agent: Participant, event: Event) -> None:
        try:
            await agent.handle(event)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 - one agent's failure becomes an event others can react to
            log.exception("%s failed handling %s", agent.name, event.type)
            await self.publish(Event("agent.failed", agent.name, {"error": f"{type(e).__name__}: {e}", "while": event.type},
                                     round=event.round, caused_by=event.id))

    async def run_until_finished(self, timeout_s: float = 1800) -> Event | None:
        """Wait for research.finished. If the bus goes quiet first (nobody is working
        and nothing finished it), publish research.stalled once so an agent can wrap up."""
        deadline = time.time() + timeout_s
        stalled = False
        waiter = asyncio.create_task(self._finished.wait())
        try:
            while not self.finished:
                if not self._tasks:
                    if stalled:
                        break  # even the stall went unanswered
                    stalled = True
                    await self.publish(Event(STALLED, "bus", {"reason": "no agent is working and the research has not finished"},
                                             round=self.log[-1].round if self.log else 1,
                                             caused_by=self.log[-1].id if self.log else None))
                    continue
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError("research run timed out")
                await asyncio.wait({waiter, *self._tasks}, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            return self.result
        finally:
            waiter.cancel()
            await self.cancel()

    async def cancel(self) -> None:
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()


class Ledger:
    """Shared spend and limits. Agents consult it; nothing here makes decisions for them."""

    def __init__(self, budget_usd: float, max_rounds: int, min_score: int):
        self.budget_usd = budget_usd
        self.max_rounds = max_rounds
        self.min_score = min_score
        self.cost_by_agent: dict[str, float] = defaultdict(float)
        self.calls_by_agent: dict[str, int] = defaultdict(int)
        self.tokens_by_agent: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.tools_by_agent: dict[str, int] = defaultdict(int)

    def add_llm_call(self, agent: str, usage: dict, cost: float) -> None:
        self.cost_by_agent[agent] += cost
        self.calls_by_agent[agent] += 1
        for k, v in usage.items():
            self.tokens_by_agent[agent][k] += v

    def add_tool_call(self, agent: str) -> None:
        self.tools_by_agent[agent] += 1

    @property
    def cost(self) -> float:
        return sum(self.cost_by_agent.values())

    def over_budget(self) -> bool:
        return self.cost >= self.budget_usd

    def stop_reason(self, next_round: int) -> str | None:
        """Why another round must not start, or None if it may."""
        if self.over_budget():
            return "budget"
        if next_round > self.max_rounds:
            return "max_rounds"
        return None

    def verdict(self, scores: dict[str, int]) -> str:
        """The 'good enough' rule, in code: every rubric score must reach the threshold."""
        return "accept" if scores and min(scores.values()) >= self.min_score else "revise"

    def snapshot(self) -> dict:
        agents = sorted(set(self.cost_by_agent) | set(self.tools_by_agent))
        return {
            "cost_usd": round(self.cost, 5), "budget_usd": self.budget_usd, "max_rounds": self.max_rounds, "min_score": self.min_score,
            "by_agent": {a: {"cost_usd": round(self.cost_by_agent[a], 5), "llm_calls": self.calls_by_agent[a],
                             "tool_calls": self.tools_by_agent[a], **dict(self.tokens_by_agent[a])} for a in agents},
        }

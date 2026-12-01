"""Unit tests for the from-scratch retrieval pieces. No API keys or PDFs needed."""

import numpy as np
import pytest

from rag.agent.tools import validate_input
from rag.ingest.chunking import _overlap_tail, _split_long, chunk_book
from rag.ingest.extract import Book, Paragraph, Section, Unit
from rag.search.hybrid import reciprocal_rank_fusion
from rag.search.structure import LibraryFS
from rag.search.vector import cosine_similarity, l2_normalize, top_k
from rag.text import clean_block, light_stem, tokenize


def test_clean_block_dehyphenates_and_joins_lines():
    assert clean_block("discussed in Chap‐\nter 21.\nNext line") == "discussed in Chapter 21. Next line"


def test_tokenize_folds_plurals_not_architecture():
    assert tokenize("The Microservices architectures") == ["microservice", "architecture"]
    assert light_stem("process") == "process"


def test_cosine_similarity_matches_definition():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(50, 16)).astype(np.float32)
    q = rng.normal(size=16).astype(np.float32)
    expected = np.array([row @ q / (np.linalg.norm(row) * np.linalg.norm(q)) for row in m])
    np.testing.assert_allclose(cosine_similarity(q, m), expected, rtol=1e-5)
    assert np.allclose(np.linalg.norm(l2_normalize(m), axis=1), 1)


def test_top_k_is_sorted_and_respects_row_filter():
    scores = np.array([0.1, 0.9, 0.5, 0.7, 0.3])
    assert top_k(scores, 3).tolist() == [1, 3, 2]
    assert top_k(scores, 2, rows=np.array([0, 2, 4])).tolist() == [2, 4]


def test_rrf_rewards_agreement_between_rankers():
    fused = reciprocal_rank_fusion({"bm25": [1, 2, 3], "vector": [9, 2, 8]})
    order = [row for row, _, _ in fused]
    assert order[0] == 2  # #2 in both beats #1 in only one
    assert fused[0][2] == {"bm25": 2, "vector": 2}


def _book(paras: list[tuple[int, str, int]]) -> Book:
    units = [Unit(0, "Chapter 1. Intro", "chapter", None, 1, 3, "b/01.md")]
    sections = [Section(0, "Chapter 1. Intro", 0, 1, 0, ["Chapter 1. Intro"]), Section(1, "Part A", 1, 1, 0, ["Chapter 1. Intro", "Part A"]), Section(2, "Part B", 1, 2, 0, ["Chapter 1. Intro", "Part B"])]
    return Book("b", "Book", "b.pdf", 3, 0, None, units, sections, [Paragraph(p, t, s) for p, t, s in paras])


def test_chunker_breaks_at_sections_and_keeps_pages():
    para = "This is a sentence about sagas. " * 30  # ~180 words
    chunks = chunk_book(_book([(1, para, 1), (1, para, 1), (2, para, 2)]), target_words=300, max_words=400, overlap_words=40)
    assert [c.section_path[-1] for c in chunks] == ["Part A", "Part A", "Part B"]
    assert chunks[-1].page_start == 2
    assert all(c.words <= 400 for c in chunks)


def test_split_long_and_overlap_are_sentence_aligned():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    pieces = _split_long(text, 50)
    assert all(len(p.split()) <= 50 for p in pieces)
    assert all(p.endswith(".") for p in pieces)
    tail = _overlap_tail(text, 12)
    assert tail.startswith("Sentence") and len(tail.split()) <= 12


def test_validate_input_rejects_bad_tool_args():
    schema = {"type": "object", "properties": {"query": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 20}}, "required": ["query"], "additionalProperties": False}
    assert validate_input(schema, {"query": "x", "k": "50"}) == {"query": "x", "k": 20}
    with pytest.raises(ValueError):
        validate_input(schema, {"k": 3})
    with pytest.raises(ValueError):
        validate_input(schema, {"query": "x", "rm": "-rf"})


def test_library_fs_blocks_path_escape(tmp_path):
    (tmp_path / "book").mkdir()
    (tmp_path / "book" / "01.md").write_text("# T\n\n> Book: B | PDF pp. 1-2\n\n[page 1]\n\nhello saga\n")
    fs = LibraryFS(tmp_path)
    assert fs.read_file("book/01.md", page=1)["lines"][0].startswith("[page 1")
    assert fs.grep("saga")["total_matches"] == 1
    with pytest.raises(ValueError):
        fs.read_file("../../etc/passwd")


# --- embedding cache and batching (no API calls) -------------------------------

from rag.ingest.embed import CacheLockedError, EmbeddingCache, estimate_tokens, make_batches


def test_make_batches_respects_item_and_token_caps():
    texts = ["x" * 400] * 10  # ~108 estimated tokens each
    batches = make_batches(texts, max_items=4, max_tokens=250)
    assert all(len(b) <= 4 for b in batches)
    assert all(sum(estimate_tokens(texts[i]) for i in b) <= 250 for b in batches)
    assert sorted(i for b in batches for i in b) == list(range(10))


def test_cache_roundtrip_recovers_from_torn_write(tmp_path):
    with EmbeddingCache(tmp_path, dim=4) as c:
        c.add(["a", "b"], np.eye(2, 4, dtype=np.float32))
    with open(tmp_path / "vectors.f32", "ab") as f:  # half a batch: vectors without keys
        f.write(np.ones((3, 4), dtype=np.float32).tobytes())
    with EmbeddingCache(tmp_path, dim=4) as c:
        assert set(c.index) == {"a", "b"}
        c.add(["c"], np.full((1, 4), 7, dtype=np.float32))
        np.testing.assert_array_equal(c.get_many(["b", "c"]), [[0, 1, 0, 0], [7, 7, 7, 7]])


def test_cache_lock_blocks_a_second_writer(tmp_path):
    with EmbeddingCache(tmp_path, dim=4):
        with pytest.raises(CacheLockedError):
            with EmbeddingCache(tmp_path, dim=4):
                pass

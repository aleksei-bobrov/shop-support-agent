"""Step 2 checks for the RAG pipeline. Fake embeddings, so no network and no key.

DeterministicFakeEmbedding turns the same text into the same vector, so
searching with a chunk's exact text must return that chunk with score 1.0.
"""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from shop_agent import rag, tools
from shop_agent.db import _cosine, connect, to_blob


def test_cosine_of_same_and_orthogonal_vectors():
    a, b = to_blob([1.0, 0.0]), to_blob([0.0, 2.0])
    assert _cosine(a, a) == pytest.approx(1.0)
    assert _cosine(a, b) == pytest.approx(0.0)


def test_one_chunk_per_section_with_heading_in_the_embedded_text():
    chunks = rag.split_documents()
    sections = {(c["doc"], c["section"]) for c in chunks}
    assert ("returns-policy.md", "Refunds") in sections
    assert ("products.md", "Ridgeline Rain Jacket") in sections
    for c in chunks:
        assert c["embed_text"] == f"{c['title']} › {c['section']}\n{c['text']}"
        assert 0 < len(c["text"]) <= 1200


@pytest.fixture
def fake_index(tmp_path):
    path = tmp_path / "shop.db"
    embedder = DeterministicFakeEmbedding(size=64)
    count = rag.ingest(path=path, embedder=embedder)
    return path, embedder, count


def test_ingest_stores_every_chunk(fake_index):
    path, _, count = fake_index
    conn = connect(path)
    try:
        stored = conn.execute("SELECT COUNT(*) FROM doc_chunks").fetchone()[0]
    finally:
        conn.close()
    assert stored == count == len(rag.split_documents())


def test_search_ranks_the_exact_section_first(fake_index):
    path, embedder, _ = fake_index
    target = next(c for c in rag.split_documents() if c["section"] == "Refunds")
    hits = rag.search(target["embed_text"], path=path, embedder=embedder, min_score=0.0)
    assert hits[0]["section"] == "Refunds"
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)


def test_cut_off_drops_weak_hits(fake_index):
    path, embedder, _ = fake_index
    assert rag.search("anything at all", path=path, embedder=embedder, min_score=1.01) == []


def test_search_refuses_vectors_from_another_model(fake_index):
    path, _, _ = fake_index
    with pytest.raises(RuntimeError, match="ingest"):
        rag.search("refunds", path=path, embedder=DeterministicFakeEmbedding(size=32))


HIT = {
    "id": 7, "doc": "returns-policy.md", "title": "Returns and refunds policy",
    "section": "Refunds", "text": "We inspect returns within 3 business days.", "score": 0.61,
}


def test_tool_gives_the_model_tagged_text_and_the_app_the_raw_hits(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question: [HIT])
    message = tools.search_policies.invoke(
        {"name": "search_policies", "args": {"question": "refund time?"},
         "id": "call-1", "type": "tool_call"}
    )
    assert message.content.startswith("[S7] Returns and refunds policy › Refunds\n")
    assert message.artifact == [HIT]


def test_tool_says_plainly_when_nothing_matches(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question: [])
    assert tools.search_policies.invoke({"question": "do you price match?"}) == tools.NO_RESULTS

"""RAG over SQLite.

Ingest (once, and after every document edit): split each policy document into
its ## sections, embed "title › section + text", store one row per section.

Search (every question): embed the question, let SQL rank all rows by cosine
similarity, keep the best few above a relevance cut-off.
"""

from functools import lru_cache
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from shop_agent.db import DB_PATH, DOCS_DIR, connect, create_schema, to_blob

# Hits scoring below this count as "the documents don't cover it".
# Chosen with scripts/calibrate.py for openai/text-embedding-3-small (evals/retrieval_calibration.md):
# answerable questions scored 0.340-0.609, unanswerable ones 0.208-0.366. The groups overlap, so the
# cut-off favors recall: every answerable question keeps its section, and near-topic gaps (price
# matching, gift wrap, store pickup) are left to the prompt rule. Re-run it if the model changes.
MIN_SCORE = 0.33
TOP_K = 4

_by_heading = MarkdownHeaderTextSplitter(headers_to_split_on=[("#", "title"), ("##", "section")])
_by_size = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=150)


def split_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """One chunk per ## section. A section over 1,200 characters is cut further."""
    chunks = []
    for path in sorted(docs_dir.glob("*.md")):
        for part in _by_heading.split_text(path.read_text(encoding="utf-8")):
            title = part.metadata.get("title", path.stem)
            section = part.metadata.get("section", "Overview")  # text before the first ##
            content = part.page_content.replace("  \n", "\n").strip()
            for piece in _by_size.split_text(content):
                chunks.append({
                    "doc": path.name,
                    "title": title,
                    "section": section,
                    "text": piece,
                    # The heading is embedded with the text: "Refunds" helps a
                    # question about money back find this section.
                    "embed_text": f"{title} › {section}\n{piece}",
                })
    return chunks


@lru_cache(maxsize=1)
def _default_embedder():
    # Imported here so tests can use fake embeddings without an API key.
    from shop_agent.llm import embeddings

    return embeddings()


def _model_name(embedder) -> str:
    return getattr(embedder, "model", None) or type(embedder).__name__


def ingest(path: Path | str = DB_PATH, embedder=None, docs_dir: Path = DOCS_DIR) -> int:
    """Replace all stored chunks with freshly embedded ones. Returns the chunk count."""
    embedder = embedder or _default_embedder()
    chunks = split_documents(docs_dir)
    vectors = embedder.embed_documents([c["embed_text"] for c in chunks])
    model = _model_name(embedder)

    conn = connect(path)
    try:
        create_schema(conn)  # adds doc_chunks to a database made before Step 2
        conn.execute("DELETE FROM doc_chunks")
        conn.executemany(
            "INSERT INTO doc_chunks (doc, title, section, text, embedding, embed_model) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            [(c["doc"], c["title"], c["section"], c["text"], to_blob(v), model)
             for c, v in zip(chunks, vectors)],
        )
        conn.commit()
    finally:
        conn.close()
    return len(chunks)


def search(question: str, k: int = TOP_K, min_score: float = MIN_SCORE,
           path: Path | str = DB_PATH, embedder=None) -> list[dict]:
    """Return up to k chunks scoring at least min_score, best first.

    Each hit: {"id", "doc", "title", "section", "text", "score"}.
    """
    embedder = embedder or _default_embedder()
    vector = embedder.embed_query(question)

    conn = connect(path)
    try:
        _check_same_model(conn, _model_name(embedder), len(vector))
        rows = conn.execute(
            "SELECT id, doc, title, section, text, cosine(embedding, ?) AS score "
            "FROM doc_chunks ORDER BY score DESC LIMIT ?",
            (to_blob(vector), k),
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows if row["score"] >= min_score]


def _check_same_model(conn, model: str, dims: int) -> None:
    """Vectors from different models can't be compared; fail loudly instead of returning noise."""
    stored = conn.execute(
        "SELECT DISTINCT embed_model, length(embedding) / 4 FROM doc_chunks"
    ).fetchall()
    if not stored:
        raise RuntimeError("No document chunks yet. Run: python scripts/ingest.py")
    if [(m, d) for m, d in stored] != [(model, dims)]:
        raise RuntimeError(
            f"Chunks were embedded with {[tuple(r) for r in stored]}, but the current model is "
            f"{(model, dims)}. Re-run: python scripts/ingest.py"
        )

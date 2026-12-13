"""Tools the agent can call. Each tool enforces its own rules before touching data;
the system prompt is never the only safeguard."""

from langchain.tools import tool

from shop_agent import rag

NO_RESULTS = "NO_RELEVANT_DOCUMENTS: the shop's documents do not cover this question."


def format_hits(hits: list[dict]) -> str:
    """What the model reads: each section with its citation tag and heading."""
    return "\n\n".join(f"[S{h['id']}] {h['title']} › {h['section']}\n{h['text']}" for h in hits)


@tool(response_format="content_and_artifact")
def search_policies(question: str) -> tuple[str, list[dict]]:
    """Search Fernhollow Outdoor's shipping, returns and product documents.

    Use it before answering any question about shipping, delivery, tracking,
    returns, refunds, exchanges, warranty or products. Cite the [S<id>] tag of
    every section you use.
    """
    hits = rag.search(question)
    if not hits:
        return NO_RESULTS, []
    # Content goes to the model; the artifact (raw hits with scores) stays with
    # the app, which uses it to show sources.
    return format_hits(hits), hits

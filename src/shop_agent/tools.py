"""Tools the agent can call. Each tool enforces its own rules before touching data;
the system prompt is never the only safeguard."""

import json
from dataclasses import dataclass
from datetime import date

from langchain.tools import ToolRuntime, tool

from shop_agent import orders, rag

NO_RESULTS = "NO_RELEVANT_DOCUMENTS: the shop's documents do not cover this question."
NOT_VERIFIED = (
    "NOT_VERIFIED: the order number and email don't match an order. Ask the customer to check "
    "both. Do not say or hint whether the order exists."
)
LOCKED = (
    "LOCKED: too many failed verification attempts from this chat. Do not try again; "
    "offer to pass the chat to a team member."
)


@dataclass
class Session:
    """Per-conversation context. LangChain injects it into tools through ToolRuntime;
    the model never sees it and can't change it."""

    session_id: str  # one conversation (a new one after /reset)
    chat_id: str  # who is talking; verification locks follow the chat, not the conversation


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


def _verified_order(order_number: str, email: str, chat_id: str) -> dict | str:
    """The order, or the refusal text: the same checks for every order tool."""
    if orders.failures(chat_id) >= orders.MAX_FAILURES:
        return LOCKED
    order = orders.verify(order_number, email)
    if order is None:
        orders.record_failure(chat_id)
        return NOT_VERIFIED
    return order


@tool
def lookup_order(order_number: str, email: str, runtime: ToolRuntime[Session]) -> str:
    """Look up an order's status, tracking, dates and items.

    Needs BOTH the order number (like ORD-1001) and the email address used at
    checkout. Ask the customer for whichever is missing; never guess either one.
    """
    order = _verified_order(order_number, email, runtime.context.chat_id)
    if isinstance(order, str):
        return order
    return json.dumps(orders.public_view(order, date.today()), ensure_ascii=False)


@tool
def start_return(order_number: str, email: str, sku: str, reason: str,
                 runtime: ToolRuntime[Session]) -> str:
    """Start a return for one item of a delivered order and get its return number (RMA).

    Call it only after the customer has confirmed the order, the item and the
    reason. sku is the item's SKU as lookup_order lists it.
    """
    order = _verified_order(order_number, email, runtime.context.chat_id)
    if isinstance(order, str):
        return order
    status, detail = orders.request_return(order, sku, reason)
    if status == "NOT_ELIGIBLE":
        return f"NOT_ELIGIBLE: {detail}. Explain this to the customer and cite the returns policy."
    return (
        f"RETURN_CREATED: {detail}. Give the customer this return number and explain the next "
        "steps from the returns policy."
    )

"""Handoff tickets: everything a person needs to take over a chat.

The agent's handoff_to_human tool and the bot's error path create tickets here;
the Telegram bot posts them to the support channel and relays replies.
"""

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from shop_agent import db

REASON_LABELS = {
    "angry": "customer is upset",
    "asked_for_human": "customer asked for a person",
    "not_in_docs": "question not covered by the policies",
    "verification_locked": "too many failed order checks",
    "error": "the assistant hit an error",
}


def _connect(path: Path | str | None):
    return db.connect(path or db.DB_PATH)  # looked up at call time, so tests can redirect it


def create_ticket(*, chat_id: str, session_id: str, reason: str, issue: str,
                  transcript: list[tuple[str, str]], order_number: str | None = None,
                  order_verified: bool = False, done_so_far: str | None = None,
                  category: str | None = None, path: Path | str | None = None) -> str:
    """Save a new open ticket and return its ID, like 'T-3F9A'."""
    conn = _connect(path)
    try:
        while True:  # short random IDs: easy to type in /reply, and no clash after a reseed
            ticket_id = f"T-{secrets.token_hex(2).upper()}"
            if not conn.execute("SELECT 1 FROM handoffs WHERE ticket_id = ?", (ticket_id,)).fetchone():
                break
        conn.execute(
            """INSERT INTO handoffs (ticket_id, chat_id, session_id, reason, category, order_number,
                   order_verified, issue, done_so_far, transcript, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
            (
                ticket_id, str(chat_id), session_id, reason, category,
                order_number.strip().upper() if order_number else None, int(order_verified),
                issue.strip(), (done_so_far or "").strip() or None,
                json.dumps([list(line) for line in transcript], ensure_ascii=False),
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return ticket_id


def get_ticket(ticket_id: str, path: Path | str | None = None) -> dict | None:
    conn = _connect(path)
    try:
        row = conn.execute("SELECT * FROM handoffs WHERE ticket_id = ?", (ticket_id.strip().upper(),)).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


def open_ticket_for_chat(chat_id: str, path: Path | str | None = None) -> dict | None:
    """The chat's open ticket, if any: while it is open, a person handles the chat."""
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT * FROM handoffs WHERE chat_id = ? AND status = 'open' ORDER BY created_at DESC LIMIT 1",
            (str(chat_id),),
        ).fetchone()
    finally:
        conn.close()
    return dict(row) if row else None


def resolve(ticket_id: str, path: Path | str | None = None) -> dict | None:
    """Close an open ticket. Returns it, or None if there is no such open ticket."""
    ticket = get_ticket(ticket_id, path)
    if not ticket or ticket["status"] != "open":
        return None
    conn = _connect(path)
    try:
        conn.execute("UPDATE handoffs SET status = 'resolved' WHERE ticket_id = ?", (ticket["ticket_id"],))
        conn.commit()
    finally:
        conn.close()
    return {**ticket, "status": "resolved"}


def format_ticket(ticket: dict, last_lines: int = 6) -> str:
    """The post the support channel sees: who, why, what was done, the last messages, how to answer."""
    tid = ticket["ticket_id"]
    lines = [
        f"New handoff {tid}: {REASON_LABELS.get(ticket['reason'], ticket['reason'])}",
        f"Issue: {ticket['issue']}",
    ]
    if ticket["order_number"]:
        state = "verified" if ticket["order_verified"] else "not verified"
        lines.append(f"Order: {ticket['order_number']} ({state})")
    if ticket["done_so_far"]:
        lines.append(f"Done so far: {ticket['done_so_far']}")
    if ticket.get("category"):
        lines.append(f"Category: {ticket['category']}")
    lines += ["", "Last messages:"]
    for speaker, text in json.loads(ticket["transcript"])[-last_lines:]:
        lines.append(f"{speaker}: {text[:300]}")
    lines += ["", f"Answer the customer: /reply {tid} <text>", f"Close: /resolve {tid}"]
    return "\n".join(lines)[:4000]

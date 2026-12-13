"""Step 5 checks for handoff tickets. Pure code: no LLM, no Telegram."""

import json
import re

import pytest

from shop_agent import handoffs
from shop_agent.db import connect, create_schema


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shop.db"
    conn = connect(path)
    create_schema(conn)
    conn.close()
    return path


def new_ticket(db_path, chat_id="42"):
    return handoffs.create_ticket(
        path=db_path, chat_id=chat_id, session_id="tg-42-a", reason="angry",
        issue="Parcel is late and the customer is upset.",
        transcript=[("customer", "WHERE IS MY PARCEL"), ("assistant", "Sorry to hear that.")],
        order_number="ord-1003", order_verified=True, done_so_far="Checked the order: 6 days late.",
    )


def test_ticket_is_saved_open_with_a_short_id(db_path):
    ticket_id = new_ticket(db_path)
    assert re.fullmatch(r"T-[0-9A-F]{4}", ticket_id)
    ticket = handoffs.get_ticket(ticket_id.lower(), path=db_path)  # staff may type it in lower case
    assert ticket["status"] == "open"
    assert ticket["order_number"] == "ORD-1003"
    assert json.loads(ticket["transcript"])[0] == ["customer", "WHERE IS MY PARCEL"]


def test_an_open_ticket_holds_the_chat_until_resolved(db_path):
    ticket_id = new_ticket(db_path)
    assert handoffs.open_ticket_for_chat("42", path=db_path)["ticket_id"] == ticket_id
    assert handoffs.open_ticket_for_chat("43", path=db_path) is None
    assert handoffs.resolve(ticket_id, path=db_path)["status"] == "resolved"
    assert handoffs.open_ticket_for_chat("42", path=db_path) is None
    assert handoffs.resolve(ticket_id, path=db_path) is None  # already closed


def test_channel_post_has_what_staff_need(db_path):
    text = handoffs.format_ticket(handoffs.get_ticket(new_ticket(db_path), path=db_path))
    assert "customer is upset" in text
    assert "Order: ORD-1003 (verified)" in text
    assert "customer: WHERE IS MY PARCEL" in text
    assert "/reply T-" in text and "/resolve T-" in text

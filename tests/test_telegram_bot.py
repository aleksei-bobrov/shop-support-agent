"""Step 3 checks for the Telegram front end's own logic. No connection to Telegram."""

from shop_agent import access
from shop_agent.agent import Reply
from shop_agent.db import connect, create_schema
from shop_agent.telegram_bot import EMPTY_REPLY, format_reply, session_id

HIT = {"id": 7, "title": "Returns and refunds policy", "section": "Refunds"}


def test_reply_lists_its_sources_after_the_answer():
    text = format_reply(Reply(text="Inspected within 3 business days [S7].", sources=[HIT]))
    assert text == (
        "Inspected within 3 business days [S7].\n\n"
        "Sources:\n• [S7] Returns and refunds policy › Refunds"
    )


def test_an_empty_answer_gets_a_fallback():
    assert format_reply(Reply(text="")) == EMPTY_REPLY


def test_session_is_stable_until_reset():
    chat_data = {}
    first = session_id(42, chat_data)
    assert session_id(42, chat_data) == first
    chat_data["thread"] = "fresh"  # what /reset does
    assert session_id(42, chat_data) == "tg-42-fresh"


def test_access_code_rules():
    assert access.valid_code("Abc_123-xyz")
    assert not access.valid_code("short")
    assert not access.valid_code("has spaces in it")
    assert access.code_matches("Abc_123-xyz", "Abc_123-xyz")
    assert not access.code_matches("Wrong_123-xyz", "Abc_123-xyz")


def test_invited_chats_are_remembered(tmp_path):
    path = tmp_path / "shop.db"
    conn = connect(path)
    create_schema(conn)
    conn.close()

    assert not access.is_allowed(42, path=path)
    access.allow(42, path=path)
    access.allow(42, path=path)  # a second /start is harmless
    assert access.is_allowed(42, path=path)
    assert not access.is_allowed(43, path=path)

"""Step 3 checks for the Telegram front end's own logic. No connection to Telegram."""

from datetime import date

from telegram import Chat

from shop_agent import limits
from shop_agent.agent import Reply
from shop_agent.db import connect, create_schema
from shop_agent.telegram_bot import (EMPTY_REPLY, debug_line, format_reply, is_support_chat,
                                     parse_staff_command, session_id)

HIT = {"id": 7, "title": "Returns and refunds policy", "section": "Refunds"}
DAY = date(2026, 12, 12)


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


def _empty_db(tmp_path):
    path = tmp_path / "shop.db"
    conn = connect(path)
    create_schema(conn)
    conn.close()
    return path


def test_each_chat_has_a_daily_limit(tmp_path):
    path = _empty_db(tmp_path)
    count = lambda chat, day=DAY: limits.check_and_count(chat, path=path, today=day, per_chat=3, total=100)
    assert [count(42) for _ in range(3)] == [None, None, None]
    assert count(42) == "chat"                    # fourth message today is refused
    assert count(43) is None                      # other chats are unaffected
    assert count(42, date(2026, 12, 13)) is None  # a new day starts from zero


def test_all_chats_share_a_daily_total(tmp_path):
    path = _empty_db(tmp_path)
    count = lambda chat: limits.check_and_count(chat, path=path, today=DAY, per_chat=10, total=2)
    assert count(1) is None
    assert count(2) is None
    assert count(3) == "total"


# Step 5: commands staff post in the support channel.

def test_staff_commands_are_parsed():
    assert parse_staff_command("/reply t-3f9a Hi, your parcel is on its way") == (
        "reply", "T-3F9A", "Hi, your parcel is on its way")
    assert parse_staff_command("/resolve@FernhollowBot T-3F9A") == ("resolve", "T-3F9A", "")
    assert parse_staff_command("/reply T-3F9A\nline one\nline two") == ("reply", "T-3F9A", "line one\nline two")
    assert parse_staff_command("just a note") is None


def test_only_the_support_channel_can_send_commands():
    channel = Chat(id=-1001234567890, type=Chat.CHANNEL, username="fern_support")
    assert is_support_chat(channel, "-1001234567890")
    assert is_support_chat(channel, "@Fern_Support")
    assert not is_support_chat(channel, "-100999")
    assert not is_support_chat(channel, None)


# Step 6: /debug.

def test_debug_line_shows_tools_results_and_cost_without_the_email():
    reply = Reply(
        text="...",
        tool_calls=[("search_policies", {"question": "refunds"}),
                    ("lookup_order", {"order_number": "ORD-1001", "email": "maya.chen@example.com"})],
        tool_results=[("search_policies", "[S7] Returns › Refunds\nWe inspect...\n\n[S9] Returns › Fees\n..."),
                      ("lookup_order", "NOT_VERIFIED: the order number and email don't match an order.")],
        cost=0.00042,
    )
    text = debug_line(reply, 2.04)
    assert "search_policies(question='refunds') → found S7, S9" in text
    assert "lookup_order(order_number='ORD-1001', email=(hidden)) → NOT_VERIFIED" in text
    assert "maya.chen" not in text
    assert text.endswith("cost $0.00042, 2.0 s")

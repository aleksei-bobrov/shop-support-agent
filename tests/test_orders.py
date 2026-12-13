"""Step 4 checks for verification and return rules. Pure code: no LLM, no network.

Each seed order exists to exercise one rule, so the tests walk through them.
"""

import re
from datetime import date, datetime, timedelta, timezone

import pytest

from shop_agent import orders
from shop_agent.db import DOCS_DIR
from shop_agent.seed import seed

TODAY = date(2026, 12, 11)  # seed dates are relative to this day
NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "shop.db"
    seed(path, today=TODAY)
    return path


def order(db_path, number, email):
    found = orders.verify(number, email, path=db_path)
    assert found is not None, number
    return found


def test_verification_needs_number_and_email_together(db_path):
    assert orders.verify("ORD-1001", "maya.chen@example.com", path=db_path)
    assert orders.verify("  ord-1001 ", " Maya.Chen@Example.com ", path=db_path)  # normalized
    assert orders.verify("ORD-1001", "liam.ortiz@example.com", path=db_path) is None  # someone else's email
    assert orders.verify("ORD-9999", "maya.chen@example.com", path=db_path) is None  # unknown order


def test_public_view_works_out_dates_and_hides_the_email(db_path):
    view = orders.public_view(order(db_path, "ORD-1001", "maya.chen@example.com"), TODAY)
    assert "email" not in str(view)
    assert view["customer_first_name"] == "Maya"
    assert view["days_since_delivery"] == 5
    assert view["return_window_ends"] == "2027-01-05"
    assert [i["sku"] for i in view["items"]] == ["JKT-RAIN-01", "ACC-BTL-1L"]


def test_late_parcel_shows_business_days(db_path):
    view = orders.public_view(order(db_path, "ORD-1003", "sofia.rossi@example.com"), TODAY)
    assert view["status"] == "shipped"
    assert view["business_days_past_estimate"] >= 3  # the delay policy's threshold
    assert view["business_days_since_last_scan"] >= 5


def test_three_failures_lock_the_chat_for_a_day(db_path):
    for _ in range(3):
        orders.record_failure("chat-1", path=db_path, now=NOW)
    assert orders.failures("chat-1", path=db_path, now=NOW) == 3
    assert orders.failures("chat-2", path=db_path, now=NOW) == 0  # other chats unaffected
    assert orders.failures("chat-1", path=db_path, now=NOW + timedelta(hours=25)) == 0


@pytest.mark.parametrize("number, email, sku, problem", [
    ("ORD-1001", "maya.chen@example.com", "JKT-RAIN-01", None),
    ("ORD-1010", "olivia.grant@example.com", "BAG-SLP-20", None),  # day 29 of 30
    ("ORD-1006", "ava.patel@example.com", "ACC-POLE-01", None),
    ("ORD-1006", "ava.patel@example.com", "APP-BASE-01", "final-sale"),
    ("ORD-1005", "emma.walsh@example.com", "FTW-BOOT-01", "return window ended"),
    ("ORD-1004", "noah.kim@example.com", "ACC-LAMP-400", "hasn't been delivered"),
    ("ORD-1002", "liam.ortiz@example.com", "BAG-DAY-28", "hasn't been delivered"),
    ("ORD-1007", "lucas.meyer@example.com", "BAG-SLP-20", "cancelled"),
    ("ORD-1001", "maya.chen@example.com", "TNT-2P-01", "not an item in this order"),
])
def test_return_rules_for_each_seed_order(db_path, number, email, sku, problem):
    found = orders.return_problem(order(db_path, number, email), sku, TODAY)
    if problem is None:
        assert found is None
    else:
        assert problem in found


def test_a_return_is_created_once(db_path):
    maya = order(db_path, "ORD-1001", "maya.chen@example.com")
    status, rma = orders.request_return(maya, "jkt-rain-01", "too small", path=db_path, today=TODAY)
    assert status == "RETURN_CREATED" and re.fullmatch(r"RMA-[0-9A-F]{8}", rma)
    status, detail = orders.request_return(maya, "JKT-RAIN-01", "too small", path=db_path, today=TODAY)
    assert status == "NOT_ELIGIBLE" and rma in detail


def test_return_window_matches_the_policy_document():
    policy = (DOCS_DIR / "returns-policy.md").read_text(encoding="utf-8")
    days = re.search(r"within (\d+) days of the delivery date", policy)
    assert days and int(days.group(1)) == orders.RETURN_WINDOW_DAYS

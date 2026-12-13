"""Orders and returns: verification and return rules, enforced in code.

The prompt explains these rules to the model; this module makes them true
whatever the model does. Nothing here calls an LLM, so all of it is unit-tested.
"""

import secrets
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from shop_agent import db

RETURN_WINDOW_DAYS = 30  # must match data/docs/returns-policy.md; a test checks both
MAX_FAILURES = 3  # failed verifications allowed per chat...
LOCK_HOURS = 24  # ...within this many hours


def _connect(path: Path | str | None):
    return db.connect(path or db.DB_PATH)  # looked up at call time, so tests can redirect it


def _now() -> datetime:
    return datetime.now(timezone.utc)


def normalize(order_number: str, email: str) -> tuple[str, str]:
    return order_number.strip().upper(), email.strip().lower()


def verify(order_number: str, email: str, path: Path | str | None = None) -> dict | None:
    """The order with its items, only if the number AND the email match the same row.

    A wrong email and an unknown order number both return None, so a caller
    can't tell them apart and can't probe which order numbers exist.
    """
    number, mail = normalize(order_number, email)
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT * FROM orders WHERE order_number = ? AND email = ?", (number, mail)
        ).fetchone()
        if row is None:
            return None
        items = conn.execute(
            "SELECT sku, name, qty, price_cents, final_sale FROM order_items "
            "WHERE order_number = ? ORDER BY rowid",
            (number,),
        ).fetchall()
    finally:
        conn.close()
    return {**dict(row), "items": [dict(i) for i in items]}


def failures(chat_id: str, path: Path | str | None = None, now: datetime | None = None) -> int:
    """Failed verifications by this chat in the last LOCK_HOURS."""
    since = ((now or _now()) - timedelta(hours=LOCK_HOURS)).isoformat(timespec="seconds")
    conn = _connect(path)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM verification_failures WHERE chat_id = ? AND failed_at >= ?",
            (str(chat_id), since),
        ).fetchone()[0]
    finally:
        conn.close()


def record_failure(chat_id: str, path: Path | str | None = None, now: datetime | None = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO verification_failures (chat_id, failed_at) VALUES (?, ?)",
            (str(chat_id), (now or _now()).isoformat(timespec="seconds")),
        )
        conn.commit()
    finally:
        conn.close()


def _business_days(start: date, end: date) -> int:
    """Weekdays from start up to (not including) end; public holidays are not counted."""
    return int(np.busday_count(start, end)) if end > start else 0


def public_view(order: dict, today: date) -> dict:
    """What the customer may see about their own order, plus dates worked out in code,
    so the model never has to do date arithmetic. The email is never echoed back."""
    view = {
        "order_number": order["order_number"],
        "customer_first_name": order["customer_name"].split()[0],
        "status": order["status"],
        "shipping_method": order["shipping_method"],
        "carrier": order["carrier"],
        "tracking_number": order["tracking_number"],
        "ordered_on": order["ordered_at"],
        "shipped_on": order["shipped_at"],
        "estimated_delivery": order["estimated_delivery"],
        "delivered_on": order["delivered_at"],
        "last_carrier_scan": order["last_scan"],
        "last_scan_on": order["last_scan_at"],
        "items": [
            {"sku": i["sku"], "name": i["name"], "qty": i["qty"],
             "price": f"${i['price_cents'] / 100:.2f}", "final_sale": bool(i["final_sale"])}
            for i in order["items"]
        ],
        "today": today.isoformat(),
    }
    if order["delivered_at"]:
        delivered = date.fromisoformat(order["delivered_at"])
        view["days_since_delivery"] = (today - delivered).days
        view["return_window_ends"] = (delivered + timedelta(days=RETURN_WINDOW_DAYS)).isoformat()
    elif order["status"] == "shipped" and order["estimated_delivery"]:
        view["business_days_past_estimate"] = _business_days(
            date.fromisoformat(order["estimated_delivery"]), today)
    if order["status"] == "shipped" and order["last_scan_at"]:
        view["business_days_since_last_scan"] = _business_days(
            date.fromisoformat(order["last_scan_at"]), today)
    return {key: value for key, value in view.items() if value is not None}


def return_problem(order: dict, sku: str, today: date, existing_rma: str | None = None) -> str | None:
    """Why this item can't be returned, or None if it can."""
    if order["status"] == "cancelled":
        return "the order was cancelled, so there is nothing to return"
    if order["status"] != "delivered":
        return "the order hasn't been delivered yet; a return can start after delivery"
    window_end = date.fromisoformat(order["delivered_at"]) + timedelta(days=RETURN_WINDOW_DAYS)
    if today > window_end:
        return f"the {RETURN_WINDOW_DAYS}-day return window ended on {window_end.isoformat()}"
    item = next((i for i in order["items"] if i["sku"] == sku.strip().upper()), None)
    if item is None:
        return f"{sku} is not an item in this order"
    if item["final_sale"]:
        return f"{item['name']} is a final-sale item"
    if existing_rma:
        return f"a return for this item already exists: {existing_rma}"
    return None


def request_return(order: dict, sku: str, reason: str, path: Path | str | None = None,
                   today: date | None = None) -> tuple[str, str]:
    """Create a return if the rules allow it.

    Returns ("RETURN_CREATED", rma) or ("NOT_ELIGIBLE", reason).
    """
    today = today or date.today()
    sku = sku.strip().upper()
    conn = _connect(path)
    try:
        existing = conn.execute(
            "SELECT rma FROM returns WHERE order_number = ? AND sku = ?", (order["order_number"], sku)
        ).fetchone()
        problem = return_problem(order, sku, today, existing["rma"] if existing else None)
        if problem:
            return "NOT_ELIGIBLE", problem
        rma = f"RMA-{secrets.token_hex(4).upper()}"
        conn.execute(
            "INSERT INTO returns (rma, order_number, sku, reason, status, created_at) "
            "VALUES (?, ?, ?, ?, 'requested', ?)",
            (rma, order["order_number"], sku, reason.strip()[:500], _now().isoformat(timespec="seconds")),
        )
        conn.commit()
        return "RETURN_CREATED", rma
    finally:
        conn.close()

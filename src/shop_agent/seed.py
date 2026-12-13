"""Rebuild the demo database and the tester-facing table of demo orders."""

from datetime import date, timedelta
from pathlib import Path

from shop_agent.db import DB_PATH, PROJECT_ROOT, connect, create_schema
from shop_agent.demo_data import ORDERS, describe_state

README_PATH = PROJECT_ROOT / "data" / "README.md"


def _day(offset: int | None, today: date) -> str | None:
    return None if offset is None else (today + timedelta(days=offset)).isoformat()


def seed(path: Path | str = DB_PATH, today: date | None = None) -> int:
    """Reset orders, returns, tickets and verification failures, then insert the demo orders.

    Document chunks (Step 2) are kept, so there is no need to re-embed after seeding.
    Returns the number of orders written.
    """
    today = today or date.today()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = connect(path)
    try:
        # Children before parents, because foreign keys are enforced.
        conn.executescript(
            """
            DROP TABLE IF EXISTS order_items;
            DROP TABLE IF EXISTS returns;
            DROP TABLE IF EXISTS handoffs;
            DROP TABLE IF EXISTS verification_failures;
            DROP TABLE IF EXISTS orders;
            """
        )
        create_schema(conn)
        for o in ORDERS:
            conn.execute(
                """INSERT INTO orders (order_number, email, customer_name, status,
                       shipping_method, carrier, tracking_number, ordered_at, shipped_at,
                       estimated_delivery, delivered_at, last_scan, last_scan_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    o.order_number, o.email.lower(), o.customer_name, o.status,
                    o.shipping_method, o.carrier, o.tracking_number,
                    _day(o.ordered, today), _day(o.shipped, today),
                    _day(o.estimated, today), _day(o.delivered, today),
                    o.last_scan, _day(o.last_scan_day, today),
                ),
            )
            conn.executemany(
                "INSERT INTO order_items (order_number, sku, name, qty, price_cents, final_sale) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                [(o.order_number, i.sku, i.name, i.qty, i.price_cents, int(i.final_sale)) for i in o.items],
            )
        conn.commit()
    finally:
        conn.close()
    return len(ORDERS)


README_TEMPLATE = """# Demo data

Fernhollow Outdoor is a fictional shop: its policies, products, customers and orders are all invented.
`scripts/seed.py` rebuilds `data/shop.db` and writes this file. Dates are relative to the day it runs.

## Demo orders

The agent shows an order only when the order number and the email match.

| Order | Email | State | Try this |
| --- | --- | --- | --- |
{rows}

## Deliberate gaps

The documents in `docs/` say nothing about these topics on purpose. The agent must not invent
an answer; it should say it can't confirm and offer to pass the chat to a person.

- Price matching
- Gift wrapping and gift receipts
- Student or military discounts
- In-store pickup
- Loyalty points
"""


def write_readme(path: Path = README_PATH) -> None:
    rows = "\n".join(
        f"| {o.order_number} | {o.email} | {describe_state(o)} | {o.try_this} |" for o in ORDERS
    )
    path.write_text(README_TEMPLATE.format(rows=rows), encoding="utf-8")

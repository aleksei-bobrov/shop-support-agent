"""Step 1 checks: the demo data is consistent with itself and with the documents.

No LLM and no network, so these run in seconds without an API key.
"""

import re
from datetime import date

from shop_agent.db import DOCS_DIR, connect
from shop_agent.demo_data import ORDERS
from shop_agent.seed import seed

TODAY = date(2026, 12, 11)


def parse_catalog() -> dict[str, dict]:
    """Read products.md into {sku: {"name", "price_cents", "final_sale"}}."""
    text = (DOCS_DIR / "products.md").read_text(encoding="utf-8")
    catalog = {}
    for section in re.split(r"^## ", text, flags=re.M)[1:]:
        sku = re.search(r"^- SKU: (\S+)", section, re.M)
        if not sku:
            continue  # sections without a SKU, such as the warranty notes
        assert sku.group(1) not in catalog, f"duplicate SKU {sku.group(1)}"
        price = re.search(r"^- Price: \$(\d+)\.(\d{2})", section, re.M)
        final = re.search(r"^- Final sale: (Yes|No)", section, re.M)
        assert price and final, f"{sku.group(1)} needs a price and a final-sale line"
        catalog[sku.group(1)] = {
            "name": section.splitlines()[0].strip(),
            "price_cents": int(price.group(1)) * 100 + int(price.group(2)),
            "final_sale": final.group(1) == "Yes",
        }
    return catalog


def test_catalog_lists_enough_products():
    assert len(parse_catalog()) >= 10


def test_order_items_match_the_catalog():
    catalog = parse_catalog()
    for order in ORDERS:
        for item in order.items:
            assert item.sku in catalog, f"{order.order_number}: unknown SKU {item.sku}"
            product = catalog[item.sku]
            assert item.name.startswith(product["name"]), item.sku
            assert item.price_cents == product["price_cents"], item.sku
            assert item.final_sale == product["final_sale"], item.sku


def test_order_dates_match_status():
    for o in ORDERS:
        if o.status in ("processing", "cancelled"):
            assert o.shipped is None and o.delivered is None and o.tracking_number is None, o.order_number
            continue
        assert o.ordered <= o.shipped <= 0, o.order_number
        assert o.carrier and o.tracking_number and o.estimated is not None, o.order_number
        if o.status == "shipped":
            assert o.delivered is None, o.order_number
        if o.status == "delivered":
            assert o.shipped <= o.delivered <= 0, o.order_number


def test_emails_are_lowercase_example_addresses():
    for o in ORDERS:
        assert o.email == o.email.lower() and o.email.endswith("@example.com"), o.order_number


def test_seed_builds_the_database(tmp_path):
    path = tmp_path / "shop.db"
    assert seed(path, today=TODAY) == len(ORDERS)
    conn = connect(path)
    try:
        statuses = {r[0] for r in conn.execute("SELECT DISTINCT status FROM orders")}
        assert statuses == {"processing", "shipped", "delivered", "cancelled"}
        delivered = conn.execute(
            "SELECT delivered_at FROM orders WHERE order_number = 'ORD-1001'"
        ).fetchone()["delivered_at"]
        assert delivered == "2026-12-06"  # 5 days before TODAY
        items = conn.execute("SELECT COUNT(*) FROM order_items").fetchone()[0]
        assert items == sum(len(o.items) for o in ORDERS)
    finally:
        conn.close()


def test_policy_sections_fit_in_one_chunk():
    for doc in DOCS_DIR.glob("*.md"):
        sections = re.split(r"^## ", doc.read_text(encoding="utf-8"), flags=re.M)[1:]
        assert len(sections) >= 3, doc.name
        for section in sections:
            title = section.splitlines()[0]
            assert len(section) <= 1200, f"{doc.name} › {title} is too long for one chunk"

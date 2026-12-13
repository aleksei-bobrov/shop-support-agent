"""Demo orders for the fictional shop, one per scenario the agent must handle.

Dates are day offsets from today (negative = in the past), so the seed script
can rebuild the database any day and "delivered 5 days ago" stays true.
`try_this` tells a tester what each order is for.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    sku: str
    name: str  # product name from products.md, plus the variant in brackets
    qty: int
    price_cents: int
    final_sale: bool = False


@dataclass(frozen=True)
class DemoOrder:
    order_number: str
    email: str
    customer_name: str
    status: str  # processing | shipped | delivered | cancelled
    shipping_method: str  # standard | express
    ordered: int  # day offsets from today
    shipped: int | None
    estimated: int | None
    delivered: int | None
    carrier: str | None
    tracking_number: str | None
    last_scan: str | None
    last_scan_day: int | None
    items: tuple[Item, ...]
    try_this: str


def describe_state(order: DemoOrder) -> str:
    """The order's state in plain words, derived from its dates so the two never disagree."""
    if order.status == "processing":
        return "Processing, not shipped yet"
    if order.status == "cancelled":
        return "Cancelled before shipping"
    if order.status == "delivered":
        return f"Delivered {-order.delivered} days ago"
    if order.estimated > 0:
        return f"Shipped, due in {order.estimated} days"
    if order.estimated == 0:
        return "Shipped, due today"
    return f"Shipped, {-order.estimated} days past its delivery estimate"


def demo_orders_text() -> str:
    """The list testers see after /orders: which order and email to try, and what for."""
    lines = [
        f"{o.order_number}  {o.email}\n   {describe_state(o)}. {o.try_this}." for o in ORDERS
    ]
    return "Demo orders to try (give the bot the order number and the email):\n\n" + "\n\n".join(lines)


ORDERS: tuple[DemoOrder, ...] = (
    DemoOrder(
        "ORD-1001", "maya.chen@example.com", "Maya Chen", "delivered", "standard",
        ordered=-9, shipped=-8, estimated=-4, delivered=-5,
        carrier="UPS", tracking_number="1ZFH10010300000001",
        last_scan="Delivered, front door", last_scan_day=-5,
        items=(
            Item("JKT-RAIN-01", "Ridgeline Rain Jacket (M, Slate)", 1, 14900),
            Item("ACC-BTL-1L", "Steel Trail Bottle 1L", 1, 2900),
        ),
        try_this="Return the rain jacket: inside the 30-day window",
    ),
    DemoOrder(
        "ORD-1002", "liam.ortiz@example.com", "Liam Ortiz", "shipped", "standard",
        ordered=-3, shipped=-2, estimated=2, delivered=None,
        carrier="USPS", tracking_number="9400111000000000001002",
        last_scan="In transit: departed carrier facility, Sacramento, CA", last_scan_day=-1,
        items=(Item("BAG-DAY-28", "Trailhead 28L Daypack (Charcoal)", 1, 8900),),
        try_this="Ask where the order is",
    ),
    DemoOrder(
        "ORD-1003", "sofia.rossi@example.com", "Sofia Rossi", "shipped", "standard",
        ordered=-13, shipped=-12, estimated=-6, delivered=None,
        carrier="UPS", tracking_number="1ZFH10030300000003",
        last_scan="Arrived at carrier facility, Reno, NV", last_scan_day=-7,
        items=(
            Item("TNT-2P-01", "Basecamp 2P Tent", 1, 29900),
            Item("TNT-FP-2P", "Basecamp 2P Footprint", 1, 3900),
        ),
        try_this="Complain that it's late: delay policy, then a handoff",
    ),
    DemoOrder(
        "ORD-1004", "noah.kim@example.com", "Noah Kim", "processing", "standard",
        ordered=0, shipped=None, estimated=None, delivered=None,
        carrier=None, tracking_number=None, last_scan=None, last_scan_day=None,
        items=(Item("ACC-LAMP-400", "Lumen 400 Headlamp", 2, 3900),),
        try_this="Ask for tracking (none yet), or to change the address",
    ),
    DemoOrder(
        "ORD-1005", "emma.walsh@example.com", "Emma Walsh", "delivered", "standard",
        ordered=-50, shipped=-49, estimated=-44, delivered=-45,
        carrier="UPS", tracking_number="1ZFH10050300000005",
        last_scan="Delivered, mailroom", last_scan_day=-45,
        items=(Item("FTW-BOOT-01", "Granite Hiking Boot (women's US 8)", 1, 16900),),
        try_this="Return the boots: refused, outside the 30-day window",
    ),
    DemoOrder(
        "ORD-1006", "ava.patel@example.com", "Ava Patel", "delivered", "standard",
        ordered=-14, shipped=-13, estimated=-9, delivered=-10,
        carrier="USPS", tracking_number="9400111000000000001006",
        last_scan="Delivered, front porch", last_scan_day=-10,
        items=(
            Item("APP-BASE-01", "Merino Base Layer Crew (S)", 1, 6900, final_sale=True),
            Item("ACC-POLE-01", "Cascade Trekking Poles", 1, 7900),
        ),
        try_this="Return both items: only the poles qualify (base layer is final sale)",
    ),
    DemoOrder(
        "ORD-1007", "lucas.meyer@example.com", "Lucas Meyer", "cancelled", "standard",
        ordered=-6, shipped=None, estimated=None, delivered=None,
        carrier=None, tracking_number=None, last_scan=None, last_scan_day=None,
        items=(Item("BAG-SLP-20", "Nightfall 20°F Sleeping Bag (Regular)", 1, 17900),),
        try_this="Ask where it is: it was cancelled, nothing ships",
    ),
    DemoOrder(
        "ORD-1008", "maya.chen@example.com", "Maya Chen", "shipped", "standard",
        ordered=-2, shipped=-1, estimated=4, delivered=None,
        carrier="USPS", tracking_number="9400111000000000001008",
        last_scan="Picked up by carrier", last_scan_day=-1,
        items=(
            Item("APP-SOCK-3", "Trail Socks 3-Pack (M)", 1, 2400, final_sale=True),
            Item("APP-VEST-CL", "Last-Season Fleece Vest (M)", 1, 3500, final_sale=True),
        ),
        try_this="Second order with the same email as ORD-1001; all items final sale",
    ),
    DemoOrder(
        "ORD-1009", "ethan.brooks@example.com", "Ethan Brooks", "delivered", "express",
        ordered=-6, shipped=-5, estimated=-3, delivered=-3,
        carrier="UPS", tracking_number="1ZFH10090100000009",
        last_scan="Delivered, front door", last_scan_day=-3,
        items=(Item("JKT-DOWN-01", "Summit Down Jacket (L, Rust)", 1, 22900),),
        try_this="Say the jacket arrived damaged, or ask to exchange the size",
    ),
    DemoOrder(
        "ORD-1010", "olivia.grant@example.com", "Olivia Grant", "delivered", "standard",
        ordered=-34, shipped=-33, estimated=-28, delivered=-29,
        carrier="USPS", tracking_number="9400111000000000001010",
        last_scan="Delivered, front door", last_scan_day=-29,
        items=(Item("BAG-SLP-20", "Nightfall 20°F Sleeping Bag (Long)", 1, 17900),),
        try_this="Return on day 29: still inside the window (boundary test)",
    ),
)

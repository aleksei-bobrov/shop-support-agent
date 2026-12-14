"""The seven message types, how Bitext's intents map onto them, and how the data is split.

Pure Python, no machine-learning libraries, so the unit tests can check it all.
"""

import csv
import random
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "classifier" / "data"  # git-ignored: rebuilt by prepare_data.py
MODEL_DIR = PROJECT_ROOT / "models" / "classifier"  # git-ignored: written by train.py
TEST_MESSAGES = PROJECT_ROOT / "classifier" / "test_messages.csv"  # hand-written, committed

# Label -> what it means. The big model gets these descriptions in its prompt, and the
# hand-written test messages are labeled by the same definitions.
LABELS = {
    "order_status": "where an existing order is: tracking, shipping status, a late or missing parcel",
    "cancel_change": "cancel an order, or change its items, sizes or quantities; cancellation fees",
    "returns_refunds": "return or exchange an item, the return policy, getting or tracking a refund",
    "shipping_delivery": "shipping options, costs, delivery times and places; setting or changing "
                         "the shipping address",
    "complaint": "unhappy or angry feedback about the shop, a product or the service, without "
                 "asking for a person",
    "human_request": "wants a person: a human agent, a manager, a phone number or customer service",
    "other": "anything else: account, password, payment methods, invoices, newsletter, product "
             "questions, placing an order",
}
LABEL_NAMES = list(LABELS)

# Bitext intent -> our label. Intents not listed here (account, invoice, payment,
# newsletter, review, place_order...) become "other".
INTENT_TO_LABEL = {
    "track_order": "order_status",
    "cancel_order": "cancel_change",
    "change_order": "cancel_change",
    "check_cancellation_fee": "cancel_change",
    "get_refund": "returns_refunds",
    "track_refund": "returns_refunds",
    "check_refund_policy": "returns_refunds",
    "delivery_options": "shipping_delivery",
    "delivery_period": "shipping_delivery",
    "change_shipping_address": "shipping_delivery",
    "set_up_shipping_address": "shipping_delivery",
    "complaint": "complaint",
    "contact_human_agent": "human_request",
    "contact_customer_service": "human_request",
}


def label_for(intent: str) -> str:
    return INTENT_TO_LABEL.get(intent.strip(), "other")


# Bitext writes entities as placeholders, like "track order {{Order Number}}". Real
# messages contain values, so the placeholders are filled to look like real text.
_PLACEHOLDER = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")
_VALUES = {
    "order number": lambda rng: f"ORD-{rng.randint(1000, 9999)}",
    "invoice number": lambda rng: f"INV-{rng.randint(10000, 99999)}",
    "refund amount": lambda rng: f"${rng.randint(15, 300)}",
    "currency symbol": lambda rng: "$",
    "person name": lambda rng: rng.choice(["Alex", "Sam", "Jordan", "Taylor"]),
    "delivery city": lambda rng: rng.choice(["Denver", "Portland", "Boise", "Austin"]),
    "delivery country": lambda rng: rng.choice(["Canada", "Mexico", "the UK"]),
    "website url": lambda rng: "fernhollow.com",
    "customer support phone number": lambda rng: "555-0100",
    "customer support email": lambda rng: "help@fernhollow.com",
    "company": lambda rng: "Fernhollow",
}


def fill_placeholders(text: str, rng: random.Random) -> str:
    def value(match: re.Match) -> str:
        name = match.group(1).lower()
        return _VALUES[name](rng) if name in _VALUES else name  # e.g. "online company portal info"
    return _PLACEHOLDER.sub(value, text)


def balanced_split(rows: list[dict], per_label: int, seed: int = 42) -> dict[str, list[dict]]:
    """Sample `per_label` rows of every label, then split each label 80/10/10 into
    train/val/test, so every split has the same label mix."""
    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for label in LABEL_NAMES:
        pool = [r for r in rows if r["label"] == label]
        if len(pool) < per_label:
            raise ValueError(f"only {len(pool)} rows for {label}, need {per_label}")
        sample = rng.sample(pool, per_label)
        n_val = n_test = per_label // 10
        splits["test"] += sample[:n_test]
        splits["val"] += sample[n_test:n_test + n_val]
        splits["train"] += sample[n_test + n_val:]
    for rows_ in splits.values():
        rng.shuffle(rows_)
    return splits


def read_rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

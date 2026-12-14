"""Step 7 checks for the classifier's pure parts: labels, data split, test file, metrics, report.

No torch or transformers needed, so these run with the rest of the unit tests.
"""

import random
from collections import Counter

import pytest

from classifier.labels import (INTENT_TO_LABEL, LABEL_NAMES, LABELS, TEST_MESSAGES, balanced_split,
                               fill_placeholders, label_for, read_rows)
from classifier.metrics import accuracy, confusion, macro_f1, per_label
from classifier.report import README_END, README_START, summary_table, update_readme


def test_every_type_gets_bitext_examples_and_unknown_intents_are_other():
    mapped = set(INTENT_TO_LABEL.values()) | {"other"}
    assert mapped == set(LABEL_NAMES)
    assert label_for("track_order") == "order_status"
    assert label_for("contact_human_agent") == "human_request"
    assert label_for("recover_password") == "other"


def test_placeholders_become_realistic_values():
    rng = random.Random(0)
    text = fill_placeholders("where is order {{Order Number}}? call {{Customer Support Phone Number}}", rng)
    assert "{{" not in text and "ORD-" in text and "555-0100" in text
    assert fill_placeholders("see {{Online Company Portal Info}}", rng) == "see online company portal info"


def test_split_is_balanced_disjoint_and_repeatable():
    rows = [{"text": f"{label} {i}", "label": label} for label in LABEL_NAMES for i in range(60)]
    splits = balanced_split(rows, per_label=50, seed=1)
    assert {name: len(split) for name, split in splits.items()} == {"train": 280, "val": 35, "test": 35}
    assert all(Counter(r["label"] for r in splits["test"])[label] == 5 for label in LABEL_NAMES)
    texts = [r["text"] for split in splits.values() for r in split]
    assert len(texts) == len(set(texts))
    assert balanced_split(rows, per_label=50, seed=1) == splits
    with pytest.raises(ValueError):
        balanced_split(rows, per_label=61)


def test_hand_written_messages_cover_every_type():
    rows = read_rows(TEST_MESSAGES)
    assert len(rows) == 100
    assert {r["label"] for r in rows} <= set(LABELS)
    assert min(Counter(r["label"] for r in rows).values()) >= 10
    assert len({r["text"].lower() for r in rows}) == 100


def test_metrics_match_hand_computed_values():
    true = ["a", "a", "b", "b"]
    pred = ["a", "b", "b", "b"]
    assert accuracy(true, pred) == 0.75
    scores = per_label(true, pred, labels=["a", "b"])
    assert scores["a"] == {"precision": 1.0, "recall": 0.5, "f1": pytest.approx(2 / 3), "support": 2}
    assert scores["b"]["precision"] == pytest.approx(2 / 3) and scores["b"]["recall"] == 1.0
    assert macro_f1(true, pred, labels=["a", "b"]) == pytest.approx((2 / 3 + 0.8) / 2)
    assert confusion(true, pred, labels=["a", "b"]) == [[1, 1], [0, 2]]
    assert confusion(true, ["a", "error", "b", "b"], labels=["a", "b"]) == [[1, 0, 1], [0, 2, 0]]


def test_summary_table_and_readme_block(tmp_path):
    sets = {"hand-written": [{"label": "order_status"}, {"label": "other"}]}
    runs = [
        {"name": "DistilBERT", "where": "CPU",
         "sets": {"hand-written": {"pred": ["order_status", "other"], "seconds": [0.01, 0.03], "cost": [0, 0]}}},
        {"name": "Big", "where": "API",
         "sets": {"hand-written": {"pred": ["order_status", "error"], "seconds": [0.5, 0.7],
                                   "cost": [0.0002, 0.0]}}},
    ]
    table = summary_table(runs, sets)
    assert "| Accuracy, 2 hand-written messages | 100% | 50% |" in table
    assert "| Median time per message | 20 ms (CPU) | 600 ms (API) |" in table
    assert "| Cost per 1,000 messages | $0 (runs locally) | $0.1000 |" in table

    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{README_START}\nold\n{README_END}\nrest\n", encoding="utf-8")
    assert update_readme(["new"], path=readme)
    assert readme.read_text(encoding="utf-8") == f"intro\n{README_START}\nnew\n{README_END}\nrest\n"

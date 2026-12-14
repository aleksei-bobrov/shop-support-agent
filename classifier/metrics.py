"""Accuracy, per-type precision/recall/F1 and a confusion matrix, in plain Python.

These are the standard definitions (the same numbers scikit-learn's classification_report
gives with zero_division=0), written out so the comparison needs no extra library.
"""

from classifier.labels import LABEL_NAMES


def accuracy(true: list[str], pred: list[str]) -> float:
    return sum(t == p for t, p in zip(true, pred)) / len(true)


def per_label(true: list[str], pred: list[str], labels: list[str] = LABEL_NAMES) -> dict[str, dict]:
    """Precision: of the messages predicted as X, how many were X. Recall: of the messages
    that were X, how many were found. F1: their harmonic mean."""
    report = {}
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(true, pred))
        predicted = sum(p == label for p in pred)
        actual = sum(t == label for t in true)
        precision = tp / predicted if predicted else 0.0
        recall = tp / actual if actual else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        report[label] = {"precision": precision, "recall": recall, "f1": f1, "support": actual}
    return report


def macro_f1(true: list[str], pred: list[str], labels: list[str] = LABEL_NAMES) -> float:
    """F1 averaged over the types, each counting equally however many messages it has."""
    scores = per_label(true, pred, labels)
    return sum(s["f1"] for s in scores.values()) / len(scores)


def confusion(true: list[str], pred: list[str], labels: list[str] = LABEL_NAMES) -> list[list[int]]:
    """Rows are the true types, columns the predicted ones (plus "error" if a call failed)."""
    columns = labels + (["error"] if "error" in pred else [])
    return [[sum(t == row and p == col for t, p in zip(true, pred)) for col in columns] for row in labels]

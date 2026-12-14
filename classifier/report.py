"""Turn the comparison's predictions into Markdown: classifier/results.md and the README table.

Pure Python, so the unit tests can check it without a model.
"""

import statistics
from pathlib import Path

from classifier.labels import LABEL_NAMES, PROJECT_ROOT
from classifier.metrics import accuracy, confusion, macro_f1, per_label

README_PATH = PROJECT_ROOT / "README.md"
README_START, README_END = "<!-- classifier:start -->", "<!-- classifier:end -->"


def summarize(run: dict, sets: dict[str, list[dict]]) -> dict:
    """run = {"name", "sets": {set name: {"pred", "seconds", "cost"}}}; sets hold the true labels."""
    out = {}
    for set_name, rows in sets.items():
        true, pred = [r["label"] for r in rows], run["sets"][set_name]["pred"]
        out[set_name] = {"accuracy": accuracy(true, pred), "macro_f1": macro_f1(true, pred),
                         "errors": pred.count("error")}
    seconds = [s for data in run["sets"].values() for s in data["seconds"]]
    costs = [c for data in run["sets"].values() for c in data["cost"]]
    out["median_ms"] = statistics.median(seconds) * 1000
    out["cost_per_1000"] = sum(costs) / len(costs) * 1000
    return out


def summary_table(runs: list[dict], sets: dict[str, list[dict]]) -> list[str]:
    summaries = [summarize(run, sets) for run in runs]
    lines = ["| | " + " | ".join(run["name"] for run in runs) + " |", "| --- |" + " --- |" * len(runs)]
    for set_name, rows in sets.items():
        lines.append(f"| Accuracy, {len(rows)} {set_name} messages | "
                     + " | ".join(f"{s[set_name]['accuracy']:.0%}" for s in summaries) + " |")
        lines.append(f"| Macro-F1, {set_name} | "
                     + " | ".join(f"{s[set_name]['macro_f1']:.2f}" for s in summaries) + " |")
    lines.append("| Median time per message | "
                 + " | ".join(f"{s['median_ms']:.0f} ms ({run['where']})" for run, s in zip(runs, summaries)) + " |")
    lines.append("| Cost per 1,000 messages | "
                 + " | ".join(f"${s['cost_per_1000']:.4f}" if s["cost_per_1000"] else "$0 (runs locally)"
                              for s in summaries) + " |")
    return lines


def per_label_table(true: list[str], pred: list[str]) -> list[str]:
    lines = ["| Type | Precision | Recall | F1 | Messages |", "| --- | --- | --- | --- | --- |"]
    for label, s in per_label(true, pred).items():
        lines.append(f"| {label} | {s['precision']:.2f} | {s['recall']:.2f} | {s['f1']:.2f} | {s['support']} |")
    return lines


def confusion_table(true: list[str], pred: list[str]) -> list[str]:
    columns = LABEL_NAMES + (["error"] if "error" in pred else [])
    lines = ["| True ↓ / predicted → | " + " | ".join(columns) + " |", "| --- |" + " --- |" * len(columns)]
    for label, row in zip(LABEL_NAMES, confusion(true, pred)):
        lines.append(f"| **{label}** | " + " | ".join(f"**{n}**" if label == col and n else str(n or "·")
                                                       for col, n in zip(columns, row)) + " |")
    return lines


def mistakes_table(rows: list[dict], runs: list[dict], set_name: str) -> list[str]:
    preds = [run["sets"][set_name]["pred"] for run in runs]
    lines = ["| Message | True type | " + " | ".join(run["name"] for run in runs) + " |",
             "| --- | --- |" + " --- |" * len(runs)]
    for i, row in enumerate(rows):
        guesses = [p[i] for p in preds]
        if any(g != row["label"] for g in guesses):
            cells = [g if g != row["label"] else "✓" for g in guesses]
            text = row["text"].replace("|", "\\|")
            lines.append(f"| {text} | {row['label']} | " + " | ".join(cells) + " |")
    return lines if len(lines) > 2 else ["Both models got every message right."]


def results_markdown(runs: list[dict], sets: dict[str, list[dict]], training: dict | None, date: str) -> str:
    hand_name = next(iter(sets))  # the hand-written set comes first
    true = [r["label"] for r in sets[hand_name]]
    trained = (f"DistilBERT was fine-tuned on {training['train_messages']:,} Bitext messages for "
               f"{training['epochs']:g} epochs ({training['minutes']} min on {training['device']}; "
               f"validation macro-F1 {training['val_macro_f1']:.2f})." if training else
               "DistilBERT was fine-tuned with `python -m classifier.train`.")
    lines = [
        "# Classifier comparison",
        "",
        f"Written by `python -m classifier.compare` on {date}; don't edit by hand.",
        "",
        "Both classifiers sort a customer message into one of 7 types. " + trained + " "
        f"{runs[1]['name']} gets the type definitions in its prompt and answers with structured "
        "output, with no training. The hand-written messages are the fair test: Bitext's own test "
        "split is synthetic text like the training data, so it flatters the fine-tuned model.",
        "",
        *summary_table(runs, sets),
        "",
        "DistilBERT's time is one message at a time on the CPU; the big model's is the API round trip.",
        "",
    ]
    for run in runs:
        errors = run["sets"][hand_name]["pred"].count("error")
        lines += [f"## {run['name']}: per type, {hand_name} messages", "",
                  *per_label_table(true, run["sets"][hand_name]["pred"]), ""]
        if errors:
            lines += [f"{errors} calls failed and count as wrong answers.", ""]
        lines += ["Confusion matrix (rows: true type; columns: predicted type):", "",
                  *confusion_table(true, run["sets"][hand_name]["pred"]), ""]
    lines += [f"## {hand_name.capitalize()} messages either model got wrong", "",
              *mistakes_table(sets[hand_name], runs, hand_name), ""]
    return "\n".join(lines)


def update_readme(block: list[str], path: Path | None = None) -> bool:
    """Replace what sits between the README's classifier markers. False if they are gone."""
    path = path or README_PATH
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    tail = rest.split(README_END, 1)[1]
    path.write_text(f"{head}{README_START}\n" + "\n".join(block) + f"\n{README_END}{tail}", encoding="utf-8")
    return True

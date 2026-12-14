"""Compare the fine-tuned DistilBERT with a big model on the same messages.

    python -m classifier.compare --model <OpenRouter model id>    # default: AGENT_MODEL

Both classify the 100 hand-written messages in classifier/test_messages.csv and the
Bitext test split from prepare_data.py. The script writes classifier/results.md and the
comparison table in README.md. The big model's calls cost money: about 380 short calls.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from classifier.labels import DATA_DIR, MODEL_DIR, PROJECT_ROOT, TEST_MESSAGES, read_rows
from classifier.llm_classifier import make_classifier
from classifier.report import README_END, README_START, results_markdown, summary_table, update_readme
from classifier.train import MAX_TOKENS

RESULTS_PATH = PROJECT_ROOT / "classifier" / "results.md"


def distilbert_run(sets: dict[str, list[dict]]) -> dict:
    """One message at a time on the CPU, the way a small server would run it."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to("cpu").eval()
    run = {"name": "DistilBERT (fine-tuned)", "where": "CPU", "sets": {}}
    with torch.inference_mode():
        model(**tokenizer("warm up", return_tensors="pt"))  # the first call is slower; don't time it
        for set_name, rows in sets.items():
            pred, seconds = [], []
            for row in rows:
                started = time.perf_counter()
                inputs = tokenizer(row["text"], return_tensors="pt", truncation=True, max_length=MAX_TOKENS)
                pred.append(model.config.id2label[int(model(**inputs).logits.argmax(-1))])
                seconds.append(time.perf_counter() - started)
            run["sets"][set_name] = {"pred": pred, "seconds": seconds, "cost": [0.0] * len(rows)}
    return run


def llm_run(sets: dict[str, list[dict]], model: str, workers: int) -> dict:
    """Several calls in parallel to save time; each call's own round trip is timed."""
    classify = make_classifier(model)
    run = {"name": f"`{model}`", "where": "API", "sets": {}}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for set_name, rows in sets.items():
            outputs = list(pool.map(classify, [r["text"] for r in rows]))
            run["sets"][set_name] = {"pred": [o[0] for o in outputs], "seconds": [o[2] for o in outputs],
                                     "cost": [o[1] for o in outputs]}
            print(f"  {set_name}: {len(rows)} messages classified")
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare the fine-tuned classifier with a big model.")
    parser.add_argument("--model", help="OpenRouter model id for the big model (default: AGENT_MODEL)")
    parser.add_argument("--workers", type=int, default=8, help="parallel calls to the big model")
    args = parser.parse_args(argv)
    model = args.model or os.environ.get("AGENT_MODEL")  # .env is loaded by shop_agent.llm
    if not model:
        raise SystemExit("Pass --model, or set AGENT_MODEL in .env.")
    if not (MODEL_DIR / "config.json").exists():
        raise SystemExit("No trained model: run python -m classifier.train first.")

    sets = {"hand-written": read_rows(TEST_MESSAGES), "Bitext test split": read_rows(DATA_DIR / "test.csv")}
    print("DistilBERT...")
    runs = [distilbert_run(sets)]
    print(f"{model}...")
    runs.append(llm_run(sets, model, args.workers))

    training_file = MODEL_DIR / "training.json"
    training = json.loads(training_file.read_text(encoding="utf-8")) if training_file.exists() else None
    RESULTS_PATH.write_text(results_markdown(runs, sets, training, date.today().isoformat()), encoding="utf-8")
    table = summary_table(runs, sets)
    print("\n" + "\n".join(table))
    print(f"\nResults written to {RESULTS_PATH}")
    link = "Per type results, confusion matrices and every mistake: [classifier/results.md](classifier/results.md)."
    if update_readme([*table, "", link]):
        print("README table updated")
    else:
        print(f"README not updated: its {README_START} and {README_END} markers are missing")


if __name__ == "__main__":
    main()

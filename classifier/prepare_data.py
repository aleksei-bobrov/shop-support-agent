"""Download the Bitext dataset and build balanced train/val/test splits.

    python -m classifier.prepare_data

Bitext's customer-support dataset has 26,872 synthetic customer messages, each tagged
with one of 27 intents. Each intent maps to one of our 7 labels (classifier/labels.py);
400 messages per label are sampled and split 80/10/10. The splits go to classifier/data/,
which is git-ignored: the dataset's license (CDLA-Sharing-1.0) asks that copies keep it,
so the repo ships this script instead of the data.
"""

import random
from collections import Counter

from huggingface_hub import hf_hub_download

from classifier.labels import DATA_DIR, balanced_split, fill_placeholders, label_for, read_rows, write_rows

REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
FILE = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
PER_LABEL = 400
SEED = 42


def main() -> None:
    path = hf_hub_download(repo_id=REPO, filename=FILE, repo_type="dataset")
    raw = read_rows(path)
    rng = random.Random(SEED)
    rows = [{"text": fill_placeholders(r["instruction"], rng), "label": label_for(r["intent"]),
             "intent": r["intent"]} for r in raw]
    print(f"{len(rows)} messages, {len(set(r['intent'] for r in rows))} intents")
    for label, count in sorted(Counter(r["label"] for r in rows).items()):
        intents = sorted({r["intent"] for r in rows if r["label"] == label})
        print(f"  {label:18} {count:6}  from {', '.join(intents)}")

    splits = balanced_split(rows, PER_LABEL, seed=SEED)
    for name, split in splits.items():
        write_rows(DATA_DIR / f"{name}.csv", split, ["text", "label", "intent"])
        print(f"{name}: {len(split)} messages -> {DATA_DIR / (name + '.csv')}")


if __name__ == "__main__":
    main()

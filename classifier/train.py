"""Fine-tune DistilBERT to sort customer messages into the 7 types.

    python -m classifier.train      # a few minutes on an Apple Silicon Mac, longer on CPU

DistilBERT is a small (66M parameters) English model pretrained on general text. Fine-tuning
adds a 7-way classification layer on top and trains the whole network on our labeled
messages for 3 passes (epochs). After each pass the Trainer scores the validation split;
the pass with the best macro-F1 is kept. The model goes to models/classifier/ (git-ignored).
"""

import json
import tempfile
import time

import torch
import transformers
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments)

from classifier.labels import DATA_DIR, LABEL_NAMES, MODEL_DIR, read_rows
from classifier.metrics import accuracy, macro_f1

BASE_MODEL = "distilbert/distilbert-base-uncased"
MAX_TOKENS = 64  # customer messages are short; longer ones are cut


class Messages(torch.utils.data.Dataset):
    """Tokenized messages with their label numbers, in the shape the Trainer expects."""

    def __init__(self, rows: list[dict], tokenizer):
        self.encoded = tokenizer([r["text"] for r in rows], truncation=True, max_length=MAX_TOKENS)
        self.labels = [LABEL_NAMES.index(r["label"]) for r in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict:
        return {**{key: values[i] for key, values in self.encoded.items()}, "labels": self.labels[i]}


def compute_metrics(eval_pred) -> dict:
    logits, label_ids = eval_pred
    true = [LABEL_NAMES[i] for i in label_ids]
    pred = [LABEL_NAMES[i] for i in logits.argmax(-1)]
    return {"accuracy": accuracy(true, pred), "macro_f1": macro_f1(true, pred)}


def device_name() -> str:
    if torch.backends.mps.is_available():
        return "an Apple GPU via MPS"
    if torch.cuda.is_available():
        return f"a {torch.cuda.get_device_name(0)} GPU"
    return "the CPU"


def main() -> None:
    train_rows, val_rows = read_rows(DATA_DIR / "train.csv"), read_rows(DATA_DIR / "val.csv")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=len(LABEL_NAMES),
        id2label=dict(enumerate(LABEL_NAMES)), label2id={name: i for i, name in enumerate(LABEL_NAMES)},
    )
    with tempfile.TemporaryDirectory() as checkpoints:
        args = TrainingArguments(
            output_dir=checkpoints,
            learning_rate=2e-5,              # small steps: the pretrained weights are mostly right already
            per_device_train_batch_size=16,
            per_device_eval_batch_size=64,
            num_train_epochs=3,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,     # keep the epoch with the best validation macro-F1
            metric_for_best_model="macro_f1",
            logging_steps=20,
            seed=42,
            report_to="none",
        )
        trainer = Trainer(
            model=model, args=args,
            train_dataset=Messages(train_rows, tokenizer), eval_dataset=Messages(val_rows, tokenizer),
            processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
        )
        started = time.monotonic()
        trainer.train()
        minutes = (time.monotonic() - started) / 60
        scores = trainer.evaluate()
        trainer.save_model(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))

    summary = {
        "base_model": BASE_MODEL,
        "train_messages": len(train_rows),
        "val_messages": len(val_rows),
        "epochs": args.num_train_epochs,
        "minutes": round(minutes, 1),
        "device": device_name(),
        "val_accuracy": round(scores["eval_accuracy"], 4),
        "val_macro_f1": round(scores["eval_macro_f1"], 4),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    (MODEL_DIR / "training.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Model saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()

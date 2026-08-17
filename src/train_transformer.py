"""
Fine-tune DistilBERT for 3-class financial sentiment classification.

Usage:
    python -m src.train_transformer --epochs 4 --batch_size 16

Requires a GPU for reasonable training time, but will run (slowly) on CPU.
"""

import argparse
import json

import numpy as np
import pandas as pd
from datasets import Dataset
from evaluate import load as load_metric
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.utils import DATA_PROCESSED_DIR, ID2LABEL, LABEL2ID, MODELS_DIR, TRANSFORMER_MODEL_DIR, ensure_dirs

MODEL_NAME = "distilbert-base-uncased"


def load_hf_dataset():
    train_df = pd.read_csv(DATA_PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(DATA_PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(DATA_PROCESSED_DIR / "test.csv")

    cols = ["text_clean", "label"]
    return (
        Dataset.from_pandas(train_df[cols].rename(columns={"text_clean": "text"}), preserve_index=False),
        Dataset.from_pandas(val_df[cols].rename(columns={"text_clean": "text"}), preserve_index=False),
        Dataset.from_pandas(test_df[cols].rename(columns={"text_clean": "text"}), preserve_index=False),
    )


def compute_metrics_fn():
    f1_metric = load_metric("f1")
    acc_metric = load_metric("accuracy")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"]
        acc = acc_metric.compute(predictions=preds, references=labels)["accuracy"]
        return {"macro_f1": f1, "accuracy": acc}

    return compute_metrics


def train(epochs: int = 4, batch_size: int = 16, lr: float = 2e-5):
    ensure_dirs()
    train_ds, val_ds, test_ds = load_hf_dataset()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128)

    train_ds = train_ds.map(tokenize, batched=True)
    val_ds = val_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    args = TrainingArguments(
        output_dir=str(MODELS_DIR / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        logging_steps=25,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics_fn(),
    )

    trainer.train()

    test_metrics = trainer.evaluate(test_ds)
    print("Test metrics:", test_metrics)

    trainer.save_model(str(TRANSFORMER_MODEL_DIR))
    tokenizer.save_pretrained(str(TRANSFORMER_MODEL_DIR))

    with open(MODELS_DIR / "transformer_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)

    print(f"Saved fine-tuned model -> {TRANSFORMER_MODEL_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)

"""
Unified inference interface for both the classic ML model and the
fine-tuned transformer model, so the app / tests can swap between them.
"""

from dataclasses import dataclass
from typing import List

import joblib

from src.utils import (
    CLASSIC_MODEL_PATH,
    ID2LABEL,
    TRANSFORMER_MODEL_DIR,
    VECTORIZER_PATH,
    clean_text,
)


@dataclass
class Prediction:
    text: str
    label: str
    confidence: float
    probabilities: dict


class ClassicSentimentModel:
    """TF-IDF + Logistic Regression / SVM inference wrapper."""

    def __init__(self, model_path=CLASSIC_MODEL_PATH, vectorizer_path=VECTORIZER_PATH):
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        self.has_proba = hasattr(self.model, "predict_proba")

    def predict(self, texts: List[str]) -> List[Prediction]:
        cleaned = [clean_text(t) for t in texts]
        X = self.vectorizer.transform(cleaned)
        preds = self.model.predict(X)

        if self.has_proba:
            probs = self.model.predict_proba(X)
        else:
            # LinearSVC has no predict_proba; use decision_function -> softmax as a proxy
            import numpy as np

            scores = self.model.decision_function(X)
            exp = np.exp(scores - scores.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)

        results = []
        for text, pred, prob_row in zip(texts, preds, probs):
            prob_dict = {ID2LABEL[i]: float(p) for i, p in enumerate(prob_row)}
            results.append(
                Prediction(
                    text=text,
                    label=ID2LABEL[int(pred)],
                    confidence=float(max(prob_row)),
                    probabilities=prob_dict,
                )
            )
        return results


class TransformerSentimentModel:
    """Fine-tuned DistilBERT inference wrapper."""

    def __init__(self, model_dir=TRANSFORMER_MODEL_DIR):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        self.torch = torch

    def predict(self, texts: List[str]) -> List[Prediction]:
        cleaned = [clean_text(t) for t in texts]
        inputs = self.tokenizer(cleaned, truncation=True, padding=True, max_length=128, return_tensors="pt").to(
            self.device
        )
        with self.torch.no_grad():
            logits = self.model(**inputs).logits
            probs = self.torch.softmax(logits, dim=-1).cpu().numpy()

        results = []
        for text, prob_row in zip(texts, probs):
            label_id = int(prob_row.argmax())
            prob_dict = {ID2LABEL[i]: float(p) for i, p in enumerate(prob_row)}
            results.append(
                Prediction(
                    text=text,
                    label=ID2LABEL[label_id],
                    confidence=float(prob_row.max()),
                    probabilities=prob_dict,
                )
            )
        return results


def load_model(kind: str = "classic"):
    """Factory: kind is 'classic' or 'transformer'."""
    if kind == "classic":
        return ClassicSentimentModel()
    if kind == "transformer":
        return TransformerSentimentModel()
    raise ValueError(f"Unknown model kind: {kind}")


if __name__ == "__main__":
    model = load_model("classic")
    samples = [
        "The company reported record profits and raised its full-year guidance.",
        "Shares tumbled after the firm missed earnings expectations and cut its dividend.",
        "The board announced a routine change to its quarterly reporting schedule.",
    ]
    for pred in model.predict(samples):
        print(f"[{pred.label:8s} | {pred.confidence:.2f}] {pred.text}")

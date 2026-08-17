"""Shared utilities: text cleaning, label maps, path constants."""

import re
from pathlib import Path

# ---- Project paths -------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

CLASSIC_MODEL_PATH = MODELS_DIR / "classic_model.joblib"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "distilbert-finetuned"

# ---- Labels ---------------------------------------------------------------
# Financial PhraseBank uses 3 classes.
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def clean_text(text: str) -> str:
    """Lightweight cleaning tuned for financial news text.
    Keeps punctuation that carries meaning in finance text (%, $, +/-)
    since 'profit fell 2%' vs 'profit fell' matters, but strips noise
    like URLs, extra whitespace, and non-printable characters.
    """
    if not isinstance(text, str):
        return ""

    text = text.strip()
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # URLs
    text = re.sub(r"\s+", " ", text)  # collapse whitespace
    text = re.sub(r"[^a-zA-Z0-9%$.,!?'\- ]", " ", text)  # drop odd symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text


def ensure_dirs():
    """Create expected project directories if they don't already exist."""
    for d in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)

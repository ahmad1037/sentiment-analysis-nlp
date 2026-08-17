"""
Train and evaluate classic ML baselines: TF-IDF + Logistic Regression / Linear SVM.

Usage:
    python -m src.train_classic
"""

import json

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.svm import LinearSVC

from src.utils import (
    CLASSIC_MODEL_PATH,
    DATA_PROCESSED_DIR,
    ID2LABEL,
    MODELS_DIR,
    VECTORIZER_PATH,
    ensure_dirs,
)


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED_DIR / f"{name}.csv")


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
        stop_words="english",
    )


def train():
    ensure_dirs()
    train_df, val_df, test_df = load_split("train"), load_split("val"), load_split("test")

    vectorizer = build_vectorizer()
    X_train = vectorizer.fit_transform(train_df["text_clean"])
    X_val = vectorizer.transform(val_df["text_clean"])
    X_test = vectorizer.transform(test_df["text_clean"])

    y_train, y_val, y_test = train_df["label"], val_df["label"], test_df["label"]

    candidates = {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"C": [0.1, 1, 3, 10]},
        ),
        "linear_svm": (
            LinearSVC(class_weight="balanced"),
            {"C": [0.1, 1, 3, 10]},
        ),
    }

    best_model, best_name, best_f1 = None, None, -1
    results = {}

    for name, (estimator, grid) in candidates.items():
        search = GridSearchCV(estimator, grid, scoring="f1_macro", cv=5, n_jobs=-1)
        search.fit(X_train, y_train)
        val_pred = search.predict(X_val)
        val_f1 = f1_score(y_val, val_pred, average="macro")
        results[name] = {"best_params": search.best_params_, "val_macro_f1": val_f1}
        print(f"{name}: best_params={search.best_params_}, val_macro_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, best_model, best_name = val_f1, search.best_estimator_, name

    print(f"\nSelected best model: {best_name} (val_macro_f1={best_f1:.4f})")

    test_pred = best_model.predict(X_test)
    report = classification_report(y_test, test_pred, target_names=[ID2LABEL[i] for i in range(3)])
    cm = confusion_matrix(y_test, test_pred).tolist()

    print("\nTest classification report:\n", report)

    joblib.dump(best_model, CLASSIC_MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)

    metrics = {
        "model": best_name,
        "val_macro_f1": best_f1,
        "test_macro_f1": f1_score(y_test, test_pred, average="macro"),
        "confusion_matrix": cm,
        "grid_search_results": results,
    }
    with open(MODELS_DIR / "classic_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model -> {CLASSIC_MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved metrics -> {MODELS_DIR / 'classic_metrics.json'}")


if __name__ == "__main__":
    train()

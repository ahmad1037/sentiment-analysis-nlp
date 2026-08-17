"""
Unit tests. Model-dependent tests are skipped automatically if artifacts
haven't been trained yet (e.g. in a fresh CI checkout), so `pytest` always
runs cleanly, but exercises real inference once you've trained locally.
"""

import pytest

from src.utils import CLASSIC_MODEL_PATH, VECTORIZER_PATH, clean_text

MODEL_TRAINED = CLASSIC_MODEL_PATH.exists() and VECTORIZER_PATH.exists()


def test_clean_text_strips_urls_and_whitespace():
    raw = "Profits rose  2%!  See https://example.com for details.\n\n"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "  " not in cleaned
    assert cleaned == cleaned.strip()


def test_clean_text_handles_non_string_input():
    assert clean_text(None) == ""
    assert clean_text(123) == ""


def test_clean_text_preserves_financial_symbols():
    cleaned = clean_text("Revenue grew by 12% to $4.5 million.")
    assert "%" in cleaned
    assert "$" in cleaned


@pytest.mark.skipif(not MODEL_TRAINED, reason="Classic model not trained yet - run src/train_classic.py first")
def test_classic_model_predicts_expected_polarity():
    from src.predict import load_model

    model = load_model("classic")
    positive = model.predict(["The company reported record profits and raised guidance."])[0]
    negative = model.predict(["The firm missed earnings and slashed its dividend."])[0]

    assert positive.label == "positive"
    assert negative.label == "negative"
    assert 0.0 <= positive.confidence <= 1.0


@pytest.mark.skipif(not MODEL_TRAINED, reason="Classic model not trained yet - run src/train_classic.py first")
def test_prediction_probabilities_sum_to_one():
    from src.predict import load_model

    model = load_model("classic")
    pred = model.predict(["Shares were unchanged in early trading."])[0]
    total = sum(pred.probabilities.values())
    assert abs(total - 1.0) < 1e-6

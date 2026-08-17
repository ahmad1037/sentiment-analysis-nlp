# Model Card: Financial Sentiment Classifier

## Overview
Two models are trained to classify financial news sentences into **positive**, **neutral**, or **negative** sentiment, from the perspective of likely short-term stock price impact.

| | Classic ML | Transformer |
|---|---|---|
| Architecture | TF-IDF (1-2 grams) + Logistic Regression / Linear SVM (best selected via grid search) | DistilBERT (`distilbert-base-uncased`), fine-tuned |
| Training data | Financial PhraseBank, `sentences_66agree` split | Same |
| Params | N/A (sparse linear model) | ~66M |
| Typical inference | <5ms CPU | ~15-30ms CPU / <5ms GPU |

## Intended use
Educational / portfolio demonstration of an end-to-end NLP pipeline. Suitable as a **starting point** for financial news screening, not for live trading decisions.

## Data
**Financial PhraseBank** (Malo et al., 2014): ~5,000 English sentences from financial news, annotated by 16 people with finance/business backgrounds. The `66agree` subset keeps only sentences where at least two-thirds of annotators agreed on the label, balancing dataset size against label quality.

Citation:
> Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good debt or bad debt: Detecting semantic orientations in economic texts. *Journal of the Association for Information Science and Technology*, 65(4), 782-796.

## Known limitations
- Dataset skews toward **neutral** class (routine corporate announcements) - models may under-call positive/negative on ambiguous phrasing.
- Trained only on formal news-style English; performance on social media text, non-English text, or heavy financial jargon (e.g. options/derivatives terminology) is untested.
- Not evaluated for temporal drift (financial language and macro context shift over time).
- Should not be used as sole input to automated trading systems.

## Metrics
Fill in after training locally (auto-saved to `models/classic_metrics.json` and `models/transformer_metrics.json`):

| Model | Macro F1 (test) | Accuracy (test) |
|---|---|---|
| Classic ML | _fill in_ | _fill in_ |
| DistilBERT | _fill in_ | _fill in_ |

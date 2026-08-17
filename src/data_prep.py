"""
Download and prepare the Financial PhraseBank dataset.

Financial PhraseBank (Malo et al., 2014) contains ~5,000 sentences from
English-language financial news, each labeled positive / neutral / negative
by finance and business students according to how the sentence would likely
affect the mentioned company's stock price.

We load it from `atrost/financial_phrasebank`, a Parquet-native mirror of
the `sentences_50agree` subset (already split 64/16/20 train/val/test per
the FinBERT paper). The original `financial_phrasebank` dataset on the Hub
still relies on a Python loading script, which `datasets>=4.0` no longer
supports for security reasons - the Parquet mirror sidesteps that cleanly.

Reference:
Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014).
"Good debt or bad debt: Detecting semantic orientations in economic texts."
Journal of the Association for Information Science and Technology.

Usage:
    python -m src.data_prep
"""

import pandas as pd
from datasets import load_dataset

from src.utils import DATA_PROCESSED_DIR, LABEL2ID, clean_text, ensure_dirs

HF_DATASET = "atrost/financial_phrasebank"


def load_financial_phrasebank() -> dict:
    """Load the pre-split Financial PhraseBank Parquet mirror from the Hub.

    Returns a dict of DataFrames with keys "train", "val", "test", each
    with columns ["text", "label"] where label already matches
    0=negative, 1=neutral, 2=positive.
    """
    ds = load_dataset(HF_DATASET)

    splits = {}
    for hf_split, local_name in [("train", "train"), ("validation", "val"), ("test", "test")]:
        df = ds[hf_split].to_pandas().rename(columns={"sentence": "text"})
        splits[local_name] = df[["text", "label"]]
    return splits


def prepare():
    ensure_dirs()
    splits = load_financial_phrasebank()

    for name, df in splits.items():
        df["text_clean"] = df["text"].apply(clean_text)
        df = df[df["text_clean"].str.len() > 0].drop_duplicates(subset=["text_clean"])
        splits[name] = df

    all_labels = pd.concat([df["label"] for df in splits.values()])
    print(
        "Class distribution (all splits):\n",
        all_labels.value_counts().rename(index={v: k for k, v in LABEL2ID.items()}),
    )

    for name, df in splits.items():
        df.to_csv(DATA_PROCESSED_DIR / f"{name}.csv", index=False)

    sizes = {name: len(df) for name, df in splits.items()}
    print(f"Saved: {sizes} -> {DATA_PROCESSED_DIR}")


if __name__ == "__main__":
    prepare()

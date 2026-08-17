"""
Streamlit demo app for the Financial Sentiment Analysis project.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.predict import load_model  # noqa: E402
from src.utils import TRANSFORMER_MODEL_DIR  # noqa: E402

st.set_page_config(page_title="Financial Sentiment Analyzer", page_icon="📈", layout="centered")

st.title("📈 Financial News Sentiment Analyzer")
st.caption(
    "Classifies financial news / statements as **positive**, **neutral**, or **negative** "
    "from the perspective of likely stock price impact. Trained on the Financial PhraseBank dataset."
)

transformer_available = TRANSFORMER_MODEL_DIR.exists()

model_choice = st.sidebar.radio(
    "Model",
    options=["Classic ML (TF-IDF + Logistic Regression)"]
    + (["Transformer (fine-tuned DistilBERT)"] if transformer_available else []),
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**About**\n\n"
    "This app is part of an end-to-end NLP portfolio project comparing a classic "
    "ML baseline against a fine-tuned transformer for financial sentiment analysis."
)
if not transformer_available:
    st.sidebar.info("Transformer model not found. Run `python -m src.train_transformer` to enable it.")


@st.cache_resource
def get_model(kind: str):
    return load_model(kind)


kind = "transformer" if "Transformer" in model_choice else "classic"

try:
    model = get_model(kind)
except FileNotFoundError:
    st.error(
        "Model artifacts not found. Train a model first:\n\n"
        "```\npython -m src.data_prep\npython -m src.train_classic\n"
        "python -m src.train_transformer   # optional, needs GPU for speed\n```"
    )
    st.stop()

tab_single, tab_batch = st.tabs(["Single sentence", "Batch (CSV upload)"])

with tab_single:
    default_text = "The company reported record quarterly profits and raised its full-year guidance."
    text = st.text_area("Enter a financial headline or statement:", value=default_text, height=100)

    if st.button("Analyze sentiment", type="primary"):
        if text.strip():
            pred = model.predict([text])[0]
            color = {"positive": "green", "neutral": "gray", "negative": "red"}[pred.label]
            st.markdown(f"### Prediction: :{color}[{pred.label.upper()}]  ({pred.confidence:.1%} confidence)")

            prob_df = pd.DataFrame(
                {"sentiment": list(pred.probabilities.keys()), "probability": list(pred.probabilities.values())}
            )
            fig = px.bar(
                prob_df,
                x="sentiment",
                y="probability",
                color="sentiment",
                color_discrete_map={"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"},
                range_y=[0, 1],
            )
            fig.update_layout(showlegend=False, height=300)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please enter some text.")

with tab_batch:
    st.write("Upload a CSV with a `text` column to classify many statements at once.")
    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must contain a `text` column.")
        else:
            with st.spinner("Classifying..."):
                preds = model.predict(df["text"].astype(str).tolist())
            df["predicted_sentiment"] = [p.label for p in preds]
            df["confidence"] = [round(p.confidence, 3) for p in preds]
            st.dataframe(df)

            counts = df["predicted_sentiment"].value_counts().reset_index()
            counts.columns = ["sentiment", "count"]
            fig = px.pie(counts, names="sentiment", values="count", title="Sentiment distribution")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "Download results as CSV",
                df.to_csv(index=False).encode("utf-8"),
                file_name="sentiment_results.csv",
                mime="text/csv",
            )

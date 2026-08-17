# 📈 Financial News Sentiment Analysis

End-to-end NLP project that classifies financial news sentences as **positive**, **neutral**, or **negative** from the perspective of likely stock-price impact — comparing a classic ML baseline against a fine-tuned transformer, with an interactive demo app.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/YOUR_USERNAME/sentiment-analysis-nlp/actions/workflows/ci.yml/badge.svg)
![Streamlit](https://img.shields.io/badge/demo-streamlit-ff4b4b)

> Replace `YOUR_USERNAME` above once this is pushed to your own GitHub account so the CI badge resolves correctly.

---

## 🎯 Why this project

Most portfolio "sentiment analysis" projects reuse IMDB movie reviews or generic tweets. This one instead tackles **financial text**, a domain that's genuinely harder (subtle language, "beat expectations" vs "missed expectations", heavy class imbalance toward neutral corporate-speak) and directly relevant to fintech, trading, and market-research teams hiring remote AI engineers.

It's built to demonstrate the full skill set a remote AI/ML role actually needs:
- Data acquisition & cleaning
- Classic ML baseline (TF-IDF + Logistic Regression / SVM) with proper validation
- Transformer fine-tuning (DistilBERT via Hugging Face `Trainer`)
- Rigorous evaluation (macro-F1, confusion matrices, error analysis)
- A usable, deployable demo (Streamlit)
- Clean repo hygiene: tests, CI, docs, model card

## 🖼️ Demo

![App screenshot placeholder](images/demo_screenshot.png)
*Run the app locally (`streamlit run app/streamlit_app.py`) and replace this with your own screenshot or GIF.*

## 🏗️ Architecture

```mermaid
flowchart LR
    A[Financial PhraseBank\nraw dataset] --> B[Clean + split\nsrc/data_prep.py]
    B --> C[TF-IDF + Logistic\nRegression / SVM\nsrc/train_classic.py]
    B --> D[Fine-tuned\nDistilBERT\nsrc/train_transformer.py]
    C --> E[Unified inference\nsrc/predict.py]
    D --> E
    E --> F[Streamlit app\napp/streamlit_app.py]
    E --> G[pytest suite\ntests/]
```

## 📊 Dataset

**Financial PhraseBank** (Malo et al., 2014) — ~5,000 sentences from English financial news, labeled positive / neutral / negative by 16 annotators with finance/business backgrounds, based on likely stock price impact. Loaded automatically via Hugging Face `datasets` from [`atrost/financial_phrasebank`](https://huggingface.co/datasets/atrost/financial_phrasebank), a Parquet-native mirror of the `sentences_50agree` subset, pre-split 64/16/20 (train/val/test) following the FinBERT paper. (The original `financial_phrasebank` repo relies on a loading script that `datasets>=4.0` no longer supports, so this mirror is used instead.)

> Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts.* Journal of the Association for Information Science and Technology.

## 📁 Project structure

```
sentiment-analysis-nlp/
├── app/
│   └── streamlit_app.py       # Interactive demo
├── src/
│   ├── data_prep.py           # Download + clean + split dataset
│   ├── train_classic.py       # TF-IDF + LogReg/SVM training + grid search
│   ├── train_transformer.py   # DistilBERT fine-tuning
│   ├── predict.py             # Unified inference wrapper (used by app + tests)
│   └── utils.py                # Shared paths, label maps, text cleaning
├── notebooks/
│   ├── 01_eda.ipynb           # Exploratory data analysis
│   ├── 02_classic_ml.ipynb    # Classic ML training + evaluation, walkthrough
│   └── 03_transformer_finetune.ipynb
├── tests/
│   └── test_predict.py        # pytest unit tests
├── docs/
│   └── model_card.md          # Model card: intended use, limitations, metrics
├── .github/workflows/ci.yml   # GitHub Actions: lint + test on push/PR
├── Dockerfile.app              # CPU image: serves the Streamlit demo
├── Dockerfile.train            # GPU image: data prep + training
├── docker-compose.yml          # Orchestrates both images + shared volumes
├── data/                       # raw/ + processed/ (gitignored, populated by data_prep.py)
├── models/                     # trained artifacts (gitignored except small classic model)
└── requirements.txt
```

## 🚀 Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/YOUR_USERNAME/sentiment-analysis-nlp.git
cd sentiment-analysis-nlp
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Prepare the dataset (downloads Financial PhraseBank automatically)
python -m src.data_prep

# 3. Train the classic ML baseline (fast, CPU, ~1 minute)
python -m src.train_classic

# 4. (Optional, GPU recommended) Fine-tune DistilBERT
python -m src.train_transformer --epochs 4 --batch_size 16

# 5. Run tests
pytest tests/ -v

# 6. Launch the demo app
streamlit run app/streamlit_app.py
```

## 🐳 Run with Docker

Two separate images, on purpose: a small CPU-only image serves the demo app, and a GPU image (only built when you actually train) handles data prep and training. This keeps the app image lightweight and avoids shipping multi-GB CUDA libraries to something that's just serving inference.

**Prerequisites for GPU training:** Docker Desktop with the WSL2 backend, an up-to-date NVIDIA driver, and GPU support enabled in Docker Desktop settings (Settings → Resources → WSL Integration). Verify Docker can see your GPU before building:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi
```

If that doesn't print your GPU's info, fix that first — the training image will fail the same way.

**1. Prepare data and train (GPU container, one-off jobs):**

```bash
docker compose run --rm train python -m src.data_prep
docker compose run --rm train python -m src.train_classic
docker compose run --rm train python -m src.train_transformer --epochs 4 --batch_size 32
```

Each run mounts `./data` and `./models` from your host, so results persist on disk after the container exits — no need to rebuild the image to retrain with different settings.

**2. Serve the demo app (CPU container, long-running):**

```bash
docker compose up app
```

Visit `http://localhost:8501`. The app reads whatever's in `./models` from step 1, so train first.

**Rebuilding after code changes:**

```bash
docker compose build app     # after changing app/ or src/
docker compose build train   # after changing src/ training scripts
```



## 📈 Results

| Model | Test Macro-F1 | Test Accuracy | Inference latency (CPU) |
|---|---|---|---|
| TF-IDF + Logistic Regression / SVM | *fill in after training* | *fill in* | ~5ms |
| Fine-tuned DistilBERT | *fill in after training* | *fill in* | ~20ms |

Metrics are auto-saved to `models/classic_metrics.json` and `models/transformer_metrics.json` after training — copy the real numbers in here once you've run the pipeline. Don't skip this: **recruiters trust a README with real, specific numbers far more than vague claims.**

## 🧠 What this project demonstrates

- **Problem framing**: choosing a domain-specific, less-saturated dataset over generic tutorial data
- **Baseline-first methodology**: a strong, fast classic ML baseline before reaching for a transformer
- **Proper ML hygiene**: stratified train/val/test splits, grid search on validation only, held-out test evaluation
- **Model comparison**: quantitative (macro-F1) and qualitative (hard examples) comparison across approaches
- **Productionization basics**: unified inference interface, a usable demo app, tests, CI, and a Dockerized deployment

## 🔮 Future improvements

- [ ] Add explainability (SHAP / LIME) for both models
- [ ] Expand to a second dataset (e.g. earnings call transcripts) to test cross-domain generalization
- [ ] Add ONNX export + quantization for faster transformer inference
- [ ] Deploy the Streamlit app (Streamlit Community Cloud / Hugging Face Spaces) and link the live demo here
- [ ] Add active-learning loop for continuously improving on misclassified examples

## 📝 License

MIT — see [LICENSE](LICENSE).

## 👤 Author

**[AHMAD ABBAS]** — [LinkedIn](https://linkedin.com/in/ahmad1037) · [Email](mailto:ahmadabbas1037@gmail.com)

*Built as part of a portfolio for remote AI/ML engineering roles.*

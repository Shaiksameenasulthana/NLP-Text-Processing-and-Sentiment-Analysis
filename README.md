# NLP Text Processing and Sentiment Analysis

A reusable Python project that reads movie or product reviews and predicts whether they are **positive or negative**. It covers the whole workflow: text cleaning, turning words into numbers, training and comparing four classic classifiers, honest evaluation, and saving a model you can use on new text.

> **Start here:** the [Quick start](#quick-start-about-3-minutes-no-large-download) below runs the whole project in about 3 minutes, and `python scripts/run_experiments.py` reproduces every number and chart on this page.

## Results

Measured on the public 2,000-review movie corpus (Pang & Lee, 2004; 1,000 positive / 1,000 negative; a coin-flip baseline is 50%). Every number below is reproduced by `scripts/run_experiments.py`.

| Setup | Accuracy |
|---|---|
| Default settings, 4 models × 2 feature types, single 80/20 split | 81.5 – 84.8% |
| TF-IDF, log-scaled term frequency, 20k features, Logistic Regression (15-fold CV) | 85.7% ± 1.8 |
| **TF-IDF unigrams + bigrams, Linear SVM (15-fold CV)** | **87.1% ± 1.4** |
| Same model, 400-review hold-out set | 87.5% |

![Model comparison](docs/images/model_comparison.png)
![What moved the score](docs/images/ablation.png)

**What I learned (including what did *not* work)**

- Linear models are a strong, fast and explainable baseline for sparse text; the Random Forest was no better.
- Log-scaled TF plus a larger vocabulary added about 2 points; the Linear SVM with bigrams was best, though its edge over the others is about one standard deviation, so I treat it as suggestive rather than proven.
- Stemming and lemmatization gave **no reliable gain** on this dataset, and the negation fix below changed accuracy by **less than the noise** — I report both as measured instead of claiming improvements.
- **Limitation:** the model was trained on long film reviews, so short out-of-domain sentences can be misjudged (shown by `run_experiments.py`, step 6). Re-evaluate on independent data before trusting it elsewhere.

## Engineering decisions worth noting

- **No data leakage:** the data is split first, and the vectorizer learns vocabulary and IDF weights from the training text only.
- **Negation is preserved:** an early version turned *"isn't good"* into *"isn good"* (the `t` was dropped) and lost the negation. `clean_text()` now expands `n't` to `not` before stripping punctuation, and `not / no / nor / never` are kept out of the stop-word lists. Unit tests guard this.
- **Fair comparison:** models are compared on the same split and seed, and improvements are measured with repeated cross-validation (mean ± standard deviation), not one lucky split.
- **Reproducible and safe:** fixed seeds, saved run metadata, command-line scripts, 24 automated tests, and a README warning that `.joblib` files must only be loaded from trusted sources.

## Pipeline

```text
raw review ─► clean_text ─► (optional stem / lemmatize) ─► TF-IDF or Count features
                                                                 │
             saved .joblib ◄─ evaluate (accuracy, F1, confusion) ◄─ train 4 classifiers
                   │
                   └─► predict.py (one review or a CSV)
```

## Quick start (about 3 minutes, no large download)

```bash
pip install -r requirements.txt && pip install -e .
python scripts/make_sample_dataset.py          # exports 2,000 public reviews to data/raw/
python scripts/train_tfidf.py --input data/raw/movie_reviews_2000.csv --text-column review \
       --target-column sentiment --ngram-max 2 --sublinear-tf --max-features 20000 \
       --models logistic_regression linear_svm
python scripts/predict.py --model outputs/tfidf_linear_svm.joblib --text "A wonderful, moving film"
```

## Internship context

Built during my **RamanaSoft AI & Data Science internship**. The original notebook exercises were reorganised into a tested Python package with command-line scripts, and `scripts/run_experiments.py` reproduces the results end to end. This is a learning and portfolio project, not a production system.

## What this repository demonstrates

- Cleaning and normalizing review text (HTML, URLs, emojis, contractions, punctuation).
- Tokenization, stop-word handling, stemming, and lemmatization.
- CountVectorizer and TF-IDF features, with optional n-grams and log-scaled term frequency.
- Training and comparing Naive Bayes, Logistic Regression, Linear SVM and Random Forest.
- Evaluating with accuracy, weighted precision/recall/F1, classification reports and confusion matrices.
- Saving trained artifacts and running single-text or CSV batch predictions.

## Repository structure

```text
.
├── docs/images/           # Charts used in this README
├── data/                  # Local datasets (not committed)
├── examples/              # Quick-start example
├── scripts/               # Dataset export, preprocessing, training, evaluation, prediction, experiments
├── src/nlp_text_processing/
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── feature_extraction.py
│   ├── modeling.py
│   ├── preprocessing.py
│   └── tokenization.py
├── tests/
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Detailed usage

### 1. Setup

Python 3.10 or newer is recommended.

### Windows PowerShell

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Optional NLTK resources for stop-word removal and lemmatization:

```bash
python -m nltk.downloader stopwords wordnet omw-1.4 punkt punkt_tab
```

Optional spaCy support:

```bash
pip install "spacy>=3.7"
python -m spacy download en_core_web_sm
```

### 2. Dataset format

Provide a CSV with a text column (for example, `review`) and a label column (for example, `sentiment`). Example:

```csv
review,sentiment
"This movie was excellent",positive
"The story was boring",negative
```

Place datasets in `data/raw/` or pass another path to the scripts. Dataset files are excluded from GitHub. Follow the dataset provider's license and usage terms; do not commit private or large datasets.

### 3. Preprocess data

See the supported arguments before running a dataset workflow:

```bash
python scripts/preprocess_imdb.py --help
python scripts/preprocess_amazon.py --help
```

### 4. Train models

Inspect the script arguments:

```bash
python scripts/train_tfidf.py --help
python scripts/train_countvectorizer.py --help
```

Example (adjust file and column names to your CSV):

```bash
python scripts/train_tfidf.py --input data/raw/reviews.csv --text-column review --target-column sentiment --models naive_bayes logistic_regression linear_svm --test-size 0.2 --random-state 42
```

Useful options: `--ngram-max 2` (adds word pairs such as "not good"), `--sublinear-tf` (TF-IDF only), `--max-features`, and `--normalization porter|snowball|lancaster|regex|lemma`.

The training process splits the data before fitting the vectorizer. The vectorizer learns vocabulary and IDF values from training text only; held-out text is transformed using that fitted vectorizer.

### 5. Predict

Single review:

```bash
python scripts/predict.py --model outputs/tfidf_logistic_regression.joblib --text "The acting was excellent."
```

CSV batch prediction:

```bash
python scripts/predict.py --model outputs/tfidf_logistic_regression.joblib --input data/raw/unlabelled_reviews.csv --text-column review --output outputs/predictions.csv
```

### 6. Evaluate on independent data

```bash
python scripts/evaluate_model.py --input data/raw/external_reviews.csv --text-column review --target-column sentiment --model outputs/tfidf_logistic_regression.joblib
```

Use a genuinely separate labeled dataset for an external evaluation. Do not reuse the training data and describe it as independent testing.

### 7. Run tests

```bash
python -m pytest -v
```

Tests use small synthetic examples; they do not download or train on the full IMDb/Amazon datasets. To reproduce the README results and charts: `pip install -e ".[plots]"` then `python scripts/make_sample_dataset.py` and `python scripts/run_experiments.py`.

## Outputs

Training creates the following files under `outputs/`:

- A `.joblib` artifact for each trained vectorizer/classifier combination.
- JSON evaluation metrics and a text classification report per model.
- A confusion-matrix CSV per model.
- A model-comparison CSV sorted by weighted F1-score.
- A JSON file recording the vectorizer, normalization, split size, random seed, feature limit, and selected models.

Generated artifacts and experiment outputs are excluded from version control. Re-run training locally to create them.

## Reproducibility checklist

Before publishing results, run the tests, train with a documented dataset and fixed random seed, inspect the saved evaluation reports, and verify single-text and batch predictions. Record the dataset source and its permitted use. The repository does not include datasets or pre-trained model artifacts; `scripts/make_sample_dataset.py` recreates the small public one.

## Notes

- Negation words such as `not`, `no`, and `never` are retained in both the vectorizer and the NLTK stop-word removal, and `n't` contractions are expanded to `not`, because they can change meaning.
- Linear models are practical baselines for sparse, high-dimensional text features. Random Forest is included as an additional comparison model.
- Accuracy and other scores depend on dataset quality, labels, split, and preprocessing. Report only results generated by a reproducible run; the figures at the top of this README come from the notebook and apply to the 2,000-review corpus only, not to IMDb or Amazon.
- Only load Joblib model artifacts from trusted sources because pickle-based formats can execute code during loading.

## License

See [LICENSE](LICENSE).

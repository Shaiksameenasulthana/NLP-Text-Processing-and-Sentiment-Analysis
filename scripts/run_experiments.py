"""Reproduce every result and chart quoted in the README, from one command.

    python scripts/make_sample_dataset.py
    python scripts/run_experiments.py

It runs, in order:
  1. Hold-out comparison: 4 models x 2 feature types on one 80/20 split.
  2. Does stemming / lemmatization help?  (repeated cross-validation)
  3. Improvement ladder: negation fix, log-scaled TF, bigrams, Linear SVM.
  4. Final model report: classification report and confusion matrix.
  5. Top words the model learned for each class.
Charts are saved to docs/images/. Needs matplotlib: pip install matplotlib
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression  # noqa: F401  (kept for clarity)
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline

from _common import ROOT  # noqa: F401  (adds src/ to the import path)
from nlp_text_processing.data_loader import load_csv
from nlp_text_processing.evaluation import evaluate_classifier
from nlp_text_processing.feature_extraction import SENTIMENT_STOP_WORDS, build_vectorizer
from nlp_text_processing.modeling import MODEL_NAMES, build_classifier
from nlp_text_processing.preprocessing import clean_text, lemmatize_text, stem_text

SEED = 42
warnings.filterwarnings("ignore")


def cv_accuracy(texts, labels, *, model="logistic_regression", **vectorizer_options):
    """Mean and std of accuracy over 5-fold CV repeated 3 times (15 scores)."""
    options = dict(stop_words=SENTIMENT_STOP_WORDS, max_features=3000)
    options.update(vectorizer_options)
    pipeline = make_pipeline(build_vectorizer("tfidf", **options), build_classifier(model, random_state=SEED))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scores = cross_val_score(pipeline, texts, labels, cv=cv, n_jobs=-1)
    return scores.mean(), scores.std()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="data/raw/movie_reviews_2000.csv")
    parser.add_argument("--text-column", default="review")
    parser.add_argument("--target-column", default="sentiment")
    parser.add_argument("--figures", default="docs/images", help="Where to save charts.")
    parser.add_argument("--no-plots", action="store_true", help="Print results only (no matplotlib needed).")
    args = parser.parse_args()

    frame = load_csv(args.input, text_column=args.text_column, target_column=args.target_column)
    labels = frame[args.target_column].tolist()
    cleaned = [clean_text(t) for t in frame[args.text_column]]
    print(f"{len(frame)} reviews; class counts: {frame[args.target_column].value_counts().to_dict()}")

    plt = None
    if not args.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F811
        Path(args.figures).mkdir(parents=True, exist_ok=True)

    # 1. Hold-out comparison -------------------------------------------------
    print("\n[1] Hold-out comparison (single 80/20 split)")
    x_train, x_test, y_train, y_test = train_test_split(cleaned, labels, test_size=0.2, random_state=SEED, stratify=labels)
    rows = []
    for method in ("count", "tfidf"):
        vectorizer = build_vectorizer(method, stop_words=SENTIMENT_STOP_WORDS, max_features=3000)
        train_matrix = vectorizer.fit_transform(x_train)   # fitted on TRAIN text only
        test_matrix = vectorizer.transform(x_test)
        for name in MODEL_NAMES:
            model = build_classifier(name, random_state=SEED).fit(train_matrix, y_train)
            metrics = evaluate_classifier(y_test, model.predict(test_matrix))
            rows.append({"features": method, "model": name, "accuracy": metrics["accuracy"], "f1_weighted": metrics["f1_weighted"]})
    holdout = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    print(holdout.round(3).to_string(index=False))
    if plt:
        import seaborn as sns  # installed with matplotlib in most setups; falls back below
        fig, ax = plt.subplots(figsize=(8, 3.8))
        sns.barplot(data=holdout, y="model", x="accuracy", hue="features", palette=["#9bb7d4", "#1f4e79"], ax=ax)
        ax.axvline(0.5, color="crimson", ls="--", lw=1)
        ax.set_xlim(0.45, 0.95)
        ax.set_title("Single 80/20 hold-out split (400 test reviews)")
        fig.tight_layout()
        fig.savefig(Path(args.figures) / "model_comparison.png", dpi=160)
        plt.close(fig)

    # 2. Stemming / lemmatization -------------------------------------------
    print("\n[2] Does normalization help? (Logistic Regression, repeated 5-fold CV)")
    normalizers = {
        "none": lambda t: t,
        "porter": lambda t: stem_text(t, "porter"),
        "snowball": lambda t: stem_text(t, "snowball"),
        "lemma": lemmatize_text,
    }
    for name, function in normalizers.items():
        mean, std = cv_accuracy([function(t) for t in cleaned], labels)
        print(f"  {name:9s} {mean:.3f} +/- {std:.3f}")

    # 3. Improvement ladder --------------------------------------------------
    print("\n[3] Improvement ladder (repeated 5-fold CV)")
    raw_text = frame[args.text_column].tolist()
    no_negation = [clean_text(t, negations=False) for t in raw_text]
    big = dict(sublinear_tf=True, max_features=20000)
    experiments = [
        ("A  baseline", no_negation, {}, "logistic_regression"),
        ("B  + negation fix", cleaned, {}, "logistic_regression"),
        ("C  + log TF, 20k features", cleaned, big, "logistic_regression"),
        ("D  + bigrams (LogReg)", cleaned, dict(big, ngram_range=(1, 2)), "logistic_regression"),
        ("E  + bigrams (Linear SVM)", cleaned, dict(big, ngram_range=(1, 2)), "linear_svm"),
    ]
    ladder = []
    for label, texts, options, model in experiments:
        mean, std = cv_accuracy(texts, labels, model=model, **options)
        ladder.append((label, mean, std))
        print(f"  {label:28s} {mean:.3f} +/- {std:.3f}")
    if plt:
        fig, ax = plt.subplots(figsize=(8.5, 3.6))
        positions = range(len(ladder))[::-1]
        ax.barh(list(positions), [m for _, m, _ in ladder], xerr=[s for _, _, s in ladder], color="#1f4e79", ecolor="#999", capsize=3)
        ax.set_yticks(list(positions))
        ax.set_yticklabels([label for label, _, _ in ladder], fontsize=9)
        ax.set_xlim(0.80, 0.90)
        ax.set_xlabel("cross-validated accuracy (15 folds, +/- 1 std)")
        ax.set_title("What actually moved the score")
        fig.tight_layout()
        fig.savefig(Path(args.figures) / "ablation.png", dpi=160)
        plt.close(fig)

    # 4. Final model report --------------------------------------------------
    print("\n[4] Final model: Linear SVM, TF-IDF unigrams + bigrams (hold-out)")
    options = dict(stop_words=SENTIMENT_STOP_WORDS, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
    vectorizer = build_vectorizer("tfidf", **options)
    train_matrix = vectorizer.fit_transform(x_train)
    test_matrix = vectorizer.transform(x_test)
    final = build_classifier("linear_svm", random_state=SEED).fit(train_matrix, y_train)
    predictions = final.predict(test_matrix)
    metrics = evaluate_classifier(y_test, predictions)
    print(metrics["classification_report"])
    if plt:
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues", ax=ax, colorbar=False)
        ax.set_title("Linear SVM, TF-IDF 1-2 grams")
        fig.tight_layout()
        fig.savefig(Path(args.figures) / "confusion_matrix.png", dpi=160)
        plt.close(fig)

    # 5. What did the model learn? ------------------------------------------
    names = np.array(vectorizer.get_feature_names_out())
    order = np.argsort(final.coef_[0])  # classes_ = [negative, positive]
    print("[5] Strongest words")
    print("  toward NEGATIVE:", ", ".join(names[order[:12]]))
    print("  toward POSITIVE:", ", ".join(names[order[::-1][:12]]))

    # 6. Limits: new, short, out-of-domain text -----------------------------
    print("\n[6] New text (note the third one: short, out-of-domain, and the model gets it wrong)")
    samples = [
        "An absolutely wonderful, moving film with brilliant acting and a gripping story.",
        "A boring, predictable mess. The worst film I have seen this year.",
        "I don't think this movie is good, it isn't worth your time.",
    ]
    for text, label in zip(samples, final.predict(vectorizer.transform([clean_text(s) for s in samples]))):
        print(f"  {label:9s} <- {text}")
    if plt:
        print(f"\nCharts saved to {args.figures}/")


if __name__ == "__main__":
    main()

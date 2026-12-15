"""Train classical classifiers with a held-out test set."""
from __future__ import annotations
from pathlib import Path
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from .feature_extraction import build_vectorizer, SENTIMENT_STOP_WORDS
from .evaluation import evaluate_classifier, save_evaluation
from .preprocessing import clean_text, stem_text, lemmatize_text
import json
import pandas as pd

MODEL_NAMES = ("naive_bayes", "logistic_regression", "linear_svm", "random_forest")

def build_classifier(name: str, *, random_state: int = 42):
    name = name.lower()
    models = {
        "naive_bayes": MultinomialNB(),
        "random_forest": RandomForestClassifier(
            n_estimators=500, random_state=random_state, n_jobs=-1
        ),
        "logistic_regression": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=random_state
        ),
        "linear_svm": LinearSVC(class_weight="balanced", random_state=random_state),
    }
    if name not in models:
        raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")
    return models[name]

def train_experiments(texts, labels, *, vectorizer_method="tfidf",
                      models=None, test_size=0.2, random_state=42,
                      max_features=3000, output_dir="outputs", normalization="none",
                      ngram_max=1, sublinear_tf=False):
    """Fit vectorizer on train text only, train requested models and save artifacts."""
    texts = list(texts)
    labels = list(labels)
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same number of rows.")
    if len(texts) < 5:
        raise ValueError("At least five labeled rows are required for a train/test split.")
    if ngram_max < 1:
        raise ValueError("ngram_max must be at least 1.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    texts = ["" if text is None else str(text) for text in texts]
    if len(set(labels)) < 2:
        raise ValueError("Classification requires at least two distinct target classes.")
    if normalization not in {"none", "porter", "snowball", "lancaster", "regex", "lemma"}:
        raise ValueError("normalization must be none, porter, snowball, lancaster, regex, or lemma")
    texts = [clean_text(t) for t in texts]
    if normalization == "lemma":
        texts = [lemmatize_text(t) for t in texts]
    elif normalization != "none":
        texts = [stem_text(t, normalization) for t in texts]
    x_train, x_test, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state,
        stratify=labels if min(labels.count(v) for v in set(labels)) >= 2 else None,
    )
    vectorizer_options = {"ngram_range": (1, ngram_max)}
    if vectorizer_method.lower() == "tfidf":
        vectorizer_options["sublinear_tf"] = sublinear_tf  # log-scaled term frequency
    vectorizer = build_vectorizer(
        vectorizer_method, stop_words=SENTIMENT_STOP_WORDS, max_features=max_features,
        **vectorizer_options,
    )
    x_train_vec = vectorizer.fit_transform(x_train)
    x_test_vec = vectorizer.transform(x_test)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    requested = models or MODEL_NAMES
    results = {}
    summary_rows = []
    for model_name in requested:
        classifier = build_classifier(model_name, random_state=random_state)
        classifier.fit(x_train_vec, y_train)
        predictions = classifier.predict(x_test_vec)
        metrics = evaluate_classifier(y_test, predictions)
        save_evaluation(metrics, output, f"{vectorizer_method}_{model_name}")
        artifact = {
            "vectorizer": vectorizer,
            "model": classifier,
            "vectorizer_method": vectorizer_method,
            "model_name": model_name,
            "normalization": normalization,
        }
        joblib.dump(artifact, output / f"{vectorizer_method}_{model_name}.joblib")
        results[model_name] = metrics
        summary_rows.append({"vectorizer": vectorizer_method, "model": model_name, "accuracy": metrics["accuracy"], "precision_weighted": metrics["precision_weighted"], "recall_weighted": metrics["recall_weighted"], "f1_weighted": metrics["f1_weighted"]})
        print(
            f"{vectorizer_method} + {model_name}: "
            f"accuracy={metrics['accuracy']:.4f}, "
            f"precision={metrics['precision_weighted']:.4f}, "
            f"recall={metrics['recall_weighted']:.4f}, "
            f"f1={metrics['f1_weighted']:.4f}"
        )
    summary_path = output / f"{vectorizer_method}_model_comparison.csv"
    pd.DataFrame(summary_rows).sort_values("f1_weighted", ascending=False).to_csv(summary_path, index=False)
    metadata = {"vectorizer": vectorizer_method, "normalization": normalization, "test_size": test_size, "random_state": random_state, "max_features": max_features, "ngram_max": ngram_max, "sublinear_tf": sublinear_tf, "models": list(results)}
    (output / f"{vectorizer_method}_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Model comparison saved to: {summary_path}")
    return results

def predict_text(artifact_path: str | Path, texts):
    artifact = joblib.load(artifact_path)
    cleaned = [clean_text(t) for t in texts]
    normalization = artifact.get("normalization", "none")
    if normalization == "lemma":
        cleaned = [lemmatize_text(t) for t in cleaned]
    elif normalization != "none":
        cleaned = [stem_text(t, normalization) for t in cleaned]
    matrix = artifact["vectorizer"].transform(cleaned)
    return artifact["model"].predict(matrix)

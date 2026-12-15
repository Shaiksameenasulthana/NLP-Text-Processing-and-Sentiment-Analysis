import numpy as np
import pytest
from nlp_text_processing.feature_extraction import build_vectorizer
from nlp_text_processing.modeling import build_classifier, train_experiments
from nlp_text_processing.evaluation import evaluate_classifier

def test_vectorizers():
    texts = ["good film", "bad film", "great acting"]
    assert build_vectorizer("tfidf").fit_transform(texts).shape[0] == 3
    assert build_vectorizer("count").fit_transform(texts).shape[0] == 3

def test_model_factory():
    for name in ("naive_bayes", "logistic_regression", "linear_svm", "random_forest"):
        assert build_classifier(name) is not None

def test_evaluation_metrics():
    result = evaluate_classifier(["yes", "no"], ["yes", "no"])
    assert result["accuracy"] == 1.0
    assert result["f1_weighted"] == 1.0
    assert result["confusion_matrix"] == [[1, 0], [0, 1]]

def test_train_synthetic_data(tmp_path):
    texts = [
        "excellent wonderful good", "great enjoyable movie", "positive lovely film",
        "terrible awful bad", "boring disappointing movie", "negative horrible film",
        "excellent great acting", "awful boring story", "wonderful positive story",
        "bad negative acting", "great good plot", "terrible bad plot",
        "enjoyable excellent", "disappointing awful", "lovely wonderful",
        "horrible terrible", "good positive", "bad negative", "excellent movie",
        "boring movie",
    ]
    labels = ["positive"] * 10 + ["negative"] * 10
    result = train_experiments(
        texts, labels, vectorizer_method="count", models=["naive_bayes"],
        output_dir=tmp_path, max_features=100,
    )
    assert "naive_bayes" in result
    assert (tmp_path / "count_naive_bayes.joblib").exists()

def test_rejects_one_class():
    with pytest.raises(ValueError):
        train_experiments(["a", "b", "c", "d", "e"], ["same"] * 5)

def test_prediction_from_saved_artifact(tmp_path):
    from nlp_text_processing.modeling import predict_text
    texts = [
        "excellent wonderful good", "great enjoyable movie", "positive lovely film",
        "terrible awful bad", "boring disappointing movie", "negative horrible film",
        "excellent great acting", "awful boring story", "wonderful positive story",
        "bad negative acting", "great good plot", "terrible bad plot",
        "enjoyable excellent", "disappointing awful", "lovely wonderful",
        "horrible terrible", "good positive", "bad negative", "excellent movie",
        "boring movie",
    ]
    labels = ["positive"] * 10 + ["negative"] * 10
    train_experiments(texts, labels, vectorizer_method="tfidf", models=["naive_bayes"], output_dir=tmp_path)
    predictions = predict_text(tmp_path / "tfidf_naive_bayes.joblib", ["excellent movie", "awful boring"])
    assert len(predictions) == 2
    assert set(predictions).issubset({"positive", "negative"})
    assert (tmp_path / "tfidf_model_comparison.csv").exists()
    assert (tmp_path / "tfidf_run_metadata.json").exists()


@pytest.mark.parametrize("vectorizer_method", ["tfidf", "count"])
def test_all_original_classifiers_train(vectorizer_method, tmp_path):
    texts = [
        "excellent wonderful good movie", "great enjoyable film", "positive lovely acting",
        "terrible awful bad movie", "boring disappointing film", "negative horrible acting",
        "excellent great story", "awful boring plot", "wonderful positive performance",
        "bad negative story", "great good acting", "terrible bad performance",
        "enjoyable excellent film", "disappointing awful movie", "lovely wonderful acting",
        "horrible terrible plot", "good positive movie", "bad negative film",
        "excellent movie", "boring movie",
    ]
    labels = ["positive"] * 10 + ["negative"] * 10
    results = train_experiments(
        texts, labels, vectorizer_method=vectorizer_method,
        models=["naive_bayes", "random_forest", "logistic_regression", "linear_svm"],
        max_features=100, output_dir=tmp_path,
    )
    assert set(results) == {"naive_bayes", "random_forest", "logistic_regression", "linear_svm"}
    for model_name in results:
        assert (tmp_path / f"{vectorizer_method}_{model_name}.joblib").is_file()


def test_bigrams_and_sublinear_tf(tmp_path):
    import joblib
    texts = ["not good at all", "very good film", "not bad at all", "really bad film"] * 5
    labels = ["negative", "positive", "positive", "negative"] * 5
    train_experiments(texts, labels, vectorizer_method="tfidf", models=["logistic_regression"],
                      output_dir=tmp_path, ngram_max=2, sublinear_tf=True, max_features=200)
    artifact = joblib.load(tmp_path / "tfidf_logistic_regression.joblib")
    vocabulary = artifact["vectorizer"].vocabulary_
    assert "not good" in vocabulary and "not bad" in vocabulary
    assert artifact["vectorizer"].sublinear_tf is True

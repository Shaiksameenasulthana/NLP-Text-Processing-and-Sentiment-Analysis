"""Quick start: clean text, tokenize it, and optionally predict sentiment.

Run from the project root after installing the package with ``pip install -e .``:
    python examples/quick_start.py
    python examples/quick_start.py --model outputs/tfidf_logistic_regression.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

from nlp_text_processing.preprocessing import clean_text
from nlp_text_processing.tokenization import regex_words


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="outputs/tfidf_logistic_regression.joblib",
        help="Path to a trained .joblib model artifact.",
    )
    args = parser.parse_args()

    samples = [
        "<p>This movie was GREAT! Visit https://example.com 😊</p>",
        "The acting was disappointing.",
    ]

    print("TEXT PREPROCESSING")
    cleaned_samples: list[str] = []
    for sample in samples:
        cleaned = clean_text(sample)
        cleaned_samples.append(cleaned)
        print(f"Original: {sample}")
        print(f"Cleaned:  {cleaned}")
        print(f"Tokens:   {regex_words(cleaned)}")
        print()

    model_path = Path(args.model)
    if not model_path.is_file():
        print("MODEL PREDICTION SKIPPED")
        print(f"Model artifact not found: {model_path}")
        print("Train a model first, or pass an existing artifact with --model.")
        return

    # Import only when a model is available; preprocessing examples work
    # without requiring a trained artifact.
    from nlp_text_processing.modeling import predict_text

    prediction_inputs = [
        "This movie was amazing. The acting was excellent and I really enjoyed it.",
        "This movie was terrible. The acting was poor and I hated watching it.",
    ]
    predictions = predict_text(model_path, prediction_inputs)

    print("SENTIMENT PREDICTIONS")
    for review, prediction in zip(prediction_inputs, predictions):
        print(f"Review:     {review}")
        print(f"Prediction: {prediction}")
        print()


if __name__ == "__main__":
    main()

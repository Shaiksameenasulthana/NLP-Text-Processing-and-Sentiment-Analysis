"""Evaluate a saved model artifact on a separate labeled CSV file."""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import base_parser
from nlp_text_processing.data_loader import load_csv
from nlp_text_processing.modeling import predict_text
from nlp_text_processing.evaluation import evaluate_classifier, save_evaluation


def main() -> None:
    parser = base_parser(
        "Evaluate a saved model on an independent labeled CSV.",
        text_column_required=True,
    )
    parser.set_defaults(output="outputs/evaluation")
    parser.add_argument(
        "--model", required=True, help="Path to a saved .joblib model artifact."
    )
    parser.add_argument(
        "--target-column", required=True, help="Column containing the true labels."
    )
    args = parser.parse_args()

    frame = load_csv(
        args.input,
        text_column=args.text_column,
        target_column=args.target_column,
    )

    # predict_text performs the same cleaning/normalization pipeline used by
    # the saved artifact. Pass raw input text here to avoid cleaning twice.
    predictions = predict_text(args.model, frame[args.text_column].tolist())
    metrics = evaluate_classifier(
        frame[args.target_column].tolist(), predictions
    )

    name = Path(args.model).stem + "_external_test"
    save_evaluation(metrics, args.output, name)
    print(metrics["classification_report"])
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Evaluation files saved to: {args.output}")


if __name__ == "__main__":
    main()

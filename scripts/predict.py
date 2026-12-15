"""Predict sentiment/classes for text from the command line or a CSV file."""
import argparse
import pandas as pd
from _common import ROOT
from nlp_text_processing.modeling import predict_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved .joblib model artifact")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="One text string to classify")
    source.add_argument("--input", help="CSV file containing text")
    parser.add_argument("--text-column", default="review", help="Text column in input CSV")
    parser.add_argument("--output", default="outputs/predictions.csv")
    args = parser.parse_args()
    if args.text is not None:
        print(f"Prediction: {predict_text(args.model, [args.text])[0]}")
        return
    frame = pd.read_csv(args.input)
    if args.text_column not in frame.columns:
        raise ValueError(f"Column '{args.text_column}' not found. Available columns: {list(frame.columns)}")
    frame["predicted_label"] = predict_text(args.model, frame[args.text_column].fillna("").astype(str))
    from pathlib import Path
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Saved {len(frame)} predictions to {output}")


if __name__ == "__main__":
    main()

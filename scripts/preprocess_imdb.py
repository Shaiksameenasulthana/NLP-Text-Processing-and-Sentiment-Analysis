
from pathlib import Path

from _common import base_parser
from nlp_text_processing.data_loader import load_csv, save_processed_csv
from nlp_text_processing.preprocessing import (
    clean_text,
    stem_text,
    lemmatize_text,
)


def main():
    parser = base_parser("Clean and prepare the IMDb review dataset.")

    parser.add_argument(
        "--target-column",
        default="sentiment",
        help="Column containing sentiment labels.",
    )

    parser.add_argument(
        "--stopwords",
        action="store_true",
        help="Remove stopwords during text cleaning.",
    )

    parser.add_argument(
        "--normalization",
        choices=["none", "porter", "snowball", "lancaster", "regex", "lemma"],
        default="none",
    )

    args = parser.parse_args()

    # 1. Load and validate the dataset
    frame = load_csv(
        args.input,
        text_column=args.text_column,
        target_column=args.target_column,
        nrows=args.nrows,
    )

    original_count = len(frame)

    # 2. Check for identical reviews with conflicting labels
    label_counts = frame.groupby(args.text_column)[
        args.target_column
    ].nunique()

    conflicting_reviews = label_counts[label_counts > 1]

    if not conflicting_reviews.empty:
        raise ValueError(
            f"Found {len(conflicting_reviews)} identical reviews "
            "with conflicting sentiment labels. Please investigate them "
            "before preprocessing."
        )

    # 3. Remove exact duplicate reviews
    frame = frame.drop_duplicates(
        subset=[args.text_column],
        keep="first",
    ).copy()

    removed_count = original_count - len(frame)

    print(f"Original records: {original_count}")
    print(f"Duplicate records removed: {removed_count}")
    print(f"Records remaining: {len(frame)}")

    # 4. Clean review text
    frame["processed_text"] = frame[args.text_column].map(
        lambda value: clean_text(
            value,
            stopwords=args.stopwords,
        )
    )

    # 5. Apply optional stemming or lemmatization
    if args.normalization == "lemma":
        frame["processed_text"] = frame["processed_text"].map(
            lemmatize_text
        )

    elif args.normalization != "none":
        frame["processed_text"] = frame["processed_text"].map(
            lambda value: stem_text(value, args.normalization)
        )

    # 6. Check processed text
    empty_count = frame["processed_text"].str.strip().eq("").sum()

    if empty_count:
        raise ValueError(
            f"{empty_count} reviews became empty after preprocessing."
        )

    # 7. Save the processed dataset
    destination = Path(args.output) / "imdb_processed.csv"

    saved_path = save_processed_csv(frame, destination)

    print(f"\nProcessed dataset saved to: {saved_path}")
    print(f"Final records: {len(frame)}")

    print("\nSentiment distribution:")
    print(frame[args.target_column].value_counts())


if __name__ == "__main__":
    main()

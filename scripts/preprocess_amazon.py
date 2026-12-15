from pathlib import Path
from _common import base_parser
from nlp_text_processing.data_loader import load_csv, save_processed_csv
from nlp_text_processing.preprocessing import clean_text, stem_text, lemmatize_text

def main():
    parser = base_parser("Clean Amazon software review text fields.", text_column_required=False)
    parser.add_argument("--columns", nargs="+", default=["reviewText", "summary"], help="Text columns to process.")
    parser.add_argument("--normalization", choices=["none", "porter", "snowball", "lancaster", "regex", "lemma"], default="none")
    parser.add_argument("--stopwords", action="store_true")
    args = parser.parse_args()
    frame = load_csv(args.input, text_column=args.columns[0], nrows=args.nrows)
    missing = [c for c in args.columns if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing Amazon text column(s): {missing}. Available: {list(frame.columns)}")
    for column in args.columns:
        frame[column] = frame[column].fillna("").map(lambda value: clean_text(value, stopwords=args.stopwords))
        if args.normalization == "lemma":
            frame[column] = frame[column].map(lemmatize_text)
        elif args.normalization != "none":
            frame[column] = frame[column].map(lambda value: stem_text(value, args.normalization))
    destination = Path(args.output) / "amazon_reviews_processed.csv"
    print(f"Saved {len(frame)} processed rows to {save_processed_csv(frame, destination)}")
if __name__ == "__main__":
    main()

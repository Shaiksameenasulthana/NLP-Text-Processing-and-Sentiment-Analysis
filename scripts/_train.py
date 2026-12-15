from _common import base_parser
from nlp_text_processing.data_loader import load_csv
from nlp_text_processing.modeling import train_experiments, MODEL_NAMES

def run(method):
    parser = base_parser(f"Train classifiers using {method}.")
    parser.add_argument("--target-column", required=True, help="Actual classification target column.")
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--max-features", type=int, default=3000)
    parser.add_argument("--normalization", choices=["none", "porter", "snowball", "lancaster", "regex", "lemma"], default="none", help="Optional word normalization before vectorization.")
    parser.add_argument("--ngram-max", type=int, default=1, help="Largest n-gram size (2 adds word pairs such as 'not good').")
    parser.add_argument("--sublinear-tf", action="store_true", help="TF-IDF only: use 1 + log(tf) instead of raw term counts.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--allow-verified-target", action="store_true",
                        help="Acknowledge that Amazon verified is purchase verification, not sentiment.")
    args = parser.parse_args()
    if args.target_column.lower() == "verified" and not args.allow_verified_target:
        parser.error("'verified' is not a sentiment label. For a purchase-verification classification experiment, add --allow-verified-target.")
    frame = load_csv(args.input, text_column=args.text_column, target_column=args.target_column, nrows=args.nrows)
    texts = frame[args.text_column].tolist()  # train_experiments() cleans the text itself
    train_experiments(
        texts, frame[args.target_column].tolist(), vectorizer_method=method,
        models=args.models, test_size=args.test_size, random_state=args.random_state,
        max_features=args.max_features, output_dir=args.output.replace("data/processed", "outputs"),
        normalization=args.normalization, ngram_max=args.ngram_max, sublinear_tf=args.sublinear_tf,
    )
if __name__ == "__main__":
    import sys
    method = sys.argv.pop(1) if len(sys.argv) > 1 else "tfidf"
    run(method)

"""Export the 2,000-review NLTK movie-review corpus (Pang & Lee, 2004) to a CSV.

This gives a small, public, balanced dataset so the whole workflow can be reproduced
without downloading anything large:

    python scripts/make_sample_dataset.py
    python scripts/train_tfidf.py --input data/raw/movie_reviews_2000.csv \
        --text-column review --target-column sentiment
"""
from pathlib import Path
import argparse

import nltk
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="data/raw/movie_reviews_2000.csv")
    args = parser.parse_args()

    nltk.download("movie_reviews", quiet=True)
    from nltk.corpus import movie_reviews

    rows = [
        {
            "review": movie_reviews.raw(file_id).replace("\n", " "),
            "sentiment": "positive" if movie_reviews.categories(file_id)[0] == "pos" else "negative",
        }
        for file_id in movie_reviews.fileids()
    ]
    frame = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination, index=False)
    print(f"Saved {len(frame)} reviews to {destination}")
    print(frame["sentiment"].value_counts().to_string())


if __name__ == "__main__":
    main()

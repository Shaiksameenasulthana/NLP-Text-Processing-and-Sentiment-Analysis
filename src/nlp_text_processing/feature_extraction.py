"""Sparse text feature extraction."""
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep negation terms because words such as "not" and "never" can reverse sentiment.
SENTIMENT_STOP_WORDS = sorted(set(ENGLISH_STOP_WORDS) - {"no", "nor", "not", "never", "none", "nothing", "nowhere"})

def build_vectorizer(method: str = "tfidf", **kwargs):
    method = method.lower()
    if method == "tfidf":
        return TfidfVectorizer(**kwargs)
    if method in {"count", "countvectorizer"}:
        return CountVectorizer(**kwargs)
    raise ValueError("method must be 'tfidf' or 'count'")

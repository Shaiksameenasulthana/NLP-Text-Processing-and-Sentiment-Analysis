"""Reusable text cleaning and normalization functions."""
from __future__ import annotations
import re
import string
from functools import lru_cache
from typing import Iterable

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", flags=re.IGNORECASE)
_EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA70-\U0001FAFF"
    "\u2600-\u26FF"
    "\u2700-\u27BF"
    "]+",
    flags=re.UNICODE,
)

@lru_cache(maxsize=1)
def _english_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords
        # Keep negations: "not", "no", "nor" flip sentiment and must survive stop-word removal.
        return set(stopwords.words("english")) - {"no", "nor", "not"}
    except LookupError as exc:
        raise LookupError(
            "NLTK stopwords are missing. Run: python -m nltk.downloader stopwords"
        ) from exc

def lowercase(text: str) -> str:
    return str(text).lower()

def remove_html_tags(text: str) -> str:
    return _HTML_RE.sub(" ", str(text))

def remove_urls(text: str) -> str:
    return _URL_RE.sub(" ", str(text))

_IRREGULAR_CONTRACTIONS = {"won't": "will not", "can't": "can not", "cannot": "can not", "shan't": "shall not"}
_NT_RE = re.compile(r"\b(\w+)n't\b")


def expand_negations(text: str) -> str:
    """Turn "n't" contractions into the separate word "not".

    Without this step, punctuation removal splits "isn't good" into "isn t good", the
    stray "t" is dropped by the vectorizer and the negation is lost, so "isn't good" and
    "is good" look almost identical to the model.
    """
    value = str(text).replace("\u2019", "'").replace("\u2018", "'")
    for short, full in _IRREGULAR_CONTRACTIONS.items():
        value = re.sub(rf"\b{re.escape(short)}", full, value, flags=re.IGNORECASE)
    return _NT_RE.sub(r"\1 not", value)


def remove_punctuation(text: str) -> str:
    return str(text).translate(str.maketrans({char: " " for char in string.punctuation}))

def remove_emojis(text: str) -> str:
    return _EMOJI_RE.sub(" ", str(text))

def demojize(text: str) -> str:
    """Replace emoji with readable names; requires the optional emoji package."""
    try:
        import emoji
    except ImportError as exc:
        raise ImportError("Install the optional dependency with: pip install emoji") from exc
    return emoji.demojize(str(text))

def remove_stopwords(text: str, stop_words: Iterable[str] | None = None) -> str:
    words = set(stop_words) if stop_words is not None else _english_stopwords()
    return " ".join(token for token in str(text).split() if token.lower() not in words)

def clean_text(
    text: str,
    *,
    lowercase_text: bool = True,
    html: bool = True,
    urls: bool = True,
    punctuation: bool = True,
    emojis: bool = True,
    stopwords: bool = False,
    negations: bool = True,
) -> str:
    """Apply the cleaning operations in a fixed order.

    Order matters: negations are expanded *before* punctuation is stripped (otherwise the
    apostrophe is already gone), and stop-word removal is last.
    """
    value = "" if text is None else str(text)
    if lowercase_text:
        value = lowercase(value)
    if html:
        value = remove_html_tags(value)
    if urls:
        value = remove_urls(value)
    if emojis:
        value = remove_emojis(value)
    if negations:
        value = expand_negations(value)
    if punctuation:
        value = remove_punctuation(value)
    if stopwords:
        value = remove_stopwords(value)
    return re.sub(r"\s+", " ", value).strip()

def stem_text(text: str, method: str = "porter") -> str:
    """Stem whitespace-separated words with Porter, Snowball, Lancaster or regex."""
    words = str(text).split()
    if method == "regex":
        return " ".join(re.sub(r"(ing|ed|ly|es|s)$", "", w) for w in words)
    try:
        from nltk.stem import PorterStemmer, SnowballStemmer, LancasterStemmer
    except ImportError as exc:
        raise ImportError("Install NLTK: pip install nltk") from exc
    stemmers = {
        "porter": PorterStemmer(),
        "snowball": SnowballStemmer("english"),
        "lancaster": LancasterStemmer(),
    }
    if method not in stemmers:
        raise ValueError(f"Unknown stemming method: {method}")
    stemmer = stemmers[method]
    return " ".join(stemmer.stem(w) for w in words)

def lemmatize_text(text: str, *, pos: str = "v") -> str:
    """WordNet lemmatization; defaults to verb mode as in the original example."""
    try:
        from nltk.stem import WordNetLemmatizer
    except ImportError as exc:
        raise ImportError("Install NLTK: pip install nltk") from exc
    try:
        lemmatizer = WordNetLemmatizer()
        return " ".join(lemmatizer.lemmatize(w, pos=pos) for w in str(text).split())
    except LookupError as exc:
        raise LookupError(
            "NLTK WordNet data is missing. Run: python -m nltk.downloader wordnet omw-1.4"
        ) from exc

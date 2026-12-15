"""Word and sentence tokenization methods used by the project."""
from __future__ import annotations
import re

def split_words(text: str) -> list[str]:
    return str(text).split()

def regex_words(text: str) -> list[str]:
    return re.findall(r"[\w']+", str(text))

def nltk_words(text: str) -> list[str]:
    try:
        from nltk.tokenize import word_tokenize
        return word_tokenize(str(text))
    except LookupError as exc:
        raise LookupError("NLTK tokenizer data missing. Run: python -m nltk.downloader punkt punkt_tab") from exc

def nltk_sentences(text: str) -> list[str]:
    try:
        from nltk.tokenize import sent_tokenize
        return sent_tokenize(str(text))
    except LookupError as exc:
        raise LookupError("NLTK sentence tokenizer data missing. Run: python -m nltk.downloader punkt punkt_tab") from exc

def spacy_words(text: str, model: str = "en_core_web_sm") -> list[str]:
    """Optional spaCy tokenization; install spaCy and download the model first."""
    try:
        import spacy
        nlp = spacy.load(model)
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"spaCy model '{model}' is unavailable. Install spaCy and run "
            f"'python -m spacy download {model}'."
        ) from exc
    return [token.text for token in nlp(str(text))]

import pytest
from nlp_text_processing.preprocessing import (
    clean_text, remove_html_tags, remove_urls, remove_emojis,
    remove_stopwords, stem_text, lemmatize_text,
)
from nlp_text_processing.tokenization import split_words, regex_words

def test_clean_text_removes_html_urls_punctuation_and_lowercases():
    result = clean_text("<b>GREAT</b> movie! https://example.com")
    assert result == "great movie"

def test_emoji_removal():
    assert "👍" not in remove_emojis("good 👍")

def test_stopword_removal_with_explicit_words():
    assert remove_stopwords("this is a useful test", {"this", "is", "a"}) == "useful test"

def test_tokenizers():
    assert split_words("one two") == ["one", "two"]
    assert regex_words("hello, world!") == ["hello", "world"]

def test_stemming_methods():
    assert stem_text("walking", "porter") == "walk"
    assert stem_text("walking", "snowball") == "walk"
    assert stem_text("walking", "lancaster") == "walk"
    assert stem_text("walking", "regex") == "walk"

def test_invalid_stemmer():
    with pytest.raises(ValueError):
        stem_text("walking", "unknown")

def test_lemmatization_verb():
    try:
        result = lemmatize_text("walking", pos="v")
    except LookupError:
        pytest.skip("NLTK WordNet corpus is not installed")
    assert result == "walk"

def test_none_input_is_safe():
    assert clean_text(None) == ""


def test_negation_terms_are_not_removed_by_model_vectorizer():
    from nlp_text_processing.feature_extraction import SENTIMENT_STOP_WORDS
    assert "not" not in SENTIMENT_STOP_WORDS
    assert "never" not in SENTIMENT_STOP_WORDS


def test_punctuation_replacement_does_not_join_words():
    from nlp_text_processing.preprocessing import remove_punctuation
    assert remove_punctuation("good,bad") == "good bad"


def test_clean_text_handles_none_and_extra_whitespace():
    from nlp_text_processing.preprocessing import clean_text
    assert clean_text(None) == ""
    assert clean_text("  GOOD   movie!  ") == "good movie"


def test_negations_survive_cleaning():
    from nlp_text_processing.preprocessing import clean_text
    assert clean_text("I don't like it") == "i do not like it"
    assert clean_text("It isn't good, wasn't worth it") == "it is not good was not worth it"
    assert clean_text("I can't recommend it, won't buy") == "i can not recommend it will not buy"
    assert clean_text("It didn’t work") == "it did not work"


def test_negation_expansion_can_be_disabled():
    from nlp_text_processing.preprocessing import clean_text
    assert "not" not in clean_text("isn't good", negations=False).split()


def test_cleaning_is_idempotent():
    from nlp_text_processing.preprocessing import clean_text
    once = clean_text("<b>Not</b> GREAT, isn't it? https://x.io \U0001F600")
    assert clean_text(once) == once


def test_default_stopwords_keep_negations():
    from nlp_text_processing.preprocessing import remove_stopwords
    try:
        result = remove_stopwords("this is not good")
    except LookupError:
        import pytest
        pytest.skip("NLTK stopwords corpus is not installed")
    assert "not" in result.split()

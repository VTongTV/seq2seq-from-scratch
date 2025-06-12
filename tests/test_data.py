from data.preprocess import tokenize_en, tokenize_fr
from data.tokens import EOS_TOKEN


def test_tokenize_en_round_trip():
    tokens = tokenize_en("Hello World")
    assert tokens == ["hello", "world", EOS_TOKEN]


def test_tokenize_en_empty_input():
    tokens = tokenize_en("")
    assert tokens == [EOS_TOKEN]


def test_tokenize_en_punctuation_stays():
    tokens = tokenize_en("Hello, World!")
    assert tokens[-1] == EOS_TOKEN
    assert "hello," in tokens


def test_tokenize_fr_apostrophe_split():
    tokens = tokenize_fr("Je ne sais pas")
    assert tokens == ["je", "ne", "sais", "pas", EOS_TOKEN]


def test_tokenize_fr_apostrophe_separate_word():
    tokens = tokenize_fr("l'école")
    assert tokens == ["l", "'", "école", EOS_TOKEN]


def test_tokenize_fr_has_eos():
    tokens = tokenize_fr("bonjour")
    assert tokens[-1] == EOS_TOKEN
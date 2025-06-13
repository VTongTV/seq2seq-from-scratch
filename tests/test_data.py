from data.preprocess import tokenize_en, tokenize_fr
from data.reverse_source import reverse_source
from data.tokens import EOS, EOS_TOKEN, PAD, PAD_TOKEN, SOS, SOS_TOKEN, UNK, UNK_TOKEN
from data.vocabulary import Vocabulary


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


def test_vocab_special_token_positions():
    vocab = Vocabulary()
    assert vocab.lookup(PAD_TOKEN) == PAD
    assert vocab.lookup(SOS_TOKEN) == SOS
    assert vocab.lookup(EOS_TOKEN) == EOS
    assert vocab.lookup(UNK_TOKEN) == UNK


def test_vocab_add_word():
    vocab = Vocabulary()
    idx = vocab.add_word("hello")
    assert idx == 4
    assert vocab.add_word("hello") == 4


def test_vocab_lookup_unknown():
    vocab = Vocabulary()
    assert vocab.lookup("nonexistent") == UNK


def test_vocab_len():
    vocab = Vocabulary()
    vocab.add_word("a")
    vocab.add_word("b")
    assert len(vocab) == 6


def test_vocab_reverse_mapping():
    vocab = Vocabulary()
    idx = vocab.add_word("bonjour")
    assert vocab.idx2word[idx] == "bonjour"


def test_reverse_source_three_tokens():
    assert reverse_source(["a", "b", "c"]) == ["c", "b", "a"]


def test_reverse_source_single_token():
    assert reverse_source(["a"]) == ["a"]


def test_reverse_source_empty():
    assert reverse_source([]) == []


def test_reverse_source_preserves_eos_position():
    tokens = ["a", "b", "<EOS>"]
    assert reverse_source(tokens) == ["<EOS>", "b", "a"]
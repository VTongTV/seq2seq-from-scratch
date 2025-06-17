from data.bucket_sampler import BucketBatchSampler
from data.collate import collate_fn
from data.dataset import TranslationDataset, TranslationPair
from data.dataloader import get_dataloader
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


def _make_dataset():
    en_vocab = Vocabulary()
    fr_vocab = Vocabulary()
    for word in ["a", "b", "c", "d"]:
        en_vocab.add_word(word)
        fr_vocab.add_word(word)
    pairs = [
        TranslationPair(["a", "b", "<EOS>"], ["a", "b", "<EOS>"]),
        TranslationPair(["c", "d", "<EOS>"], ["c", "d", "<EOS>"]),
        TranslationPair(["a", "<EOS>"], ["a", "<EOS>"]),
    ]
    return TranslationDataset(en_vocab, fr_vocab, pairs), en_vocab, fr_vocab


def test_colate_pads_to_max_length():
    dataset, _, _ = _make_dataset()
    batch = [dataset[0], dataset[2]]
    collated = collate_fn(batch)
    assert collated["src"].shape[1] == 3
    assert collated["tgt"].shape[1] == 3


def test_collate_prepends_sos():
    dataset, _, _ = _make_dataset()
    batch = [dataset[0]]
    collated = collate_fn(batch)
    assert collated["decoder_input"][0, 0].item() == SOS


def test_dataloader_yields_correct_shapes():
    dataset, _, _ = _make_dataset()
    loader = get_dataloader(dataset, batch_size=2, shuffle=False)
    for batch in loader:
        assert batch["src"].dim() == 2
        assert batch["tgt"].dim() == 2
        assert batch["src"].size(0) == batch["tgt"].size(0)


def test_dataloader_batches_all_items():
    dataset, _, _ = _make_dataset()
    loader = get_dataloader(dataset, batch_size=2, shuffle=False)
    seen = sum(batch["src"].size(0) for batch in loader)
    assert seen == 3


def test_bucket_sampler_batches_cover_all_indices():
    lengths = [1, 2, 3, 10, 11, 12, 50, 51, 52]
    sampler = BucketBatchSampler(lengths, 3, shuffle=False)
    covered = [idx for batch in sampler for idx in batch]
    assert sorted(covered) == list(range(len(lengths)))


def test_bucket_sampler_groups_similar_lengths():
    lengths = [1, 2, 3, 50, 51, 52]
    sampler = BucketBatchSampler(lengths, 3, shuffle=False)
    batches = list(sampler)
    for batch in batches:
        batch_lens = [lengths[i] for i in batch]
        assert max(batch_lens) - min(batch_lens) <= 2
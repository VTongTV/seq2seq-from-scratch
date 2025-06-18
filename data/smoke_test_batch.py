from data.dataset import TranslationDataset, TranslationPair
from data.dataloader import get_dataloader
from data.preprocess import tokenize_en, tokenize_fr
from data.vocabulary import Vocabulary


def build_small_dataset(count=200):
    en_vocab = Vocabulary()
    fr_vocab = Vocabulary()
    pairs = []
    for i in range(count):
        en = tokenize_en(f"the cat number {i} sits here today")
        fr = tokenize_fr(f"le chat numero {i} est assis ici aujourd hui")
        for word in en:
            en_vocab.add_word(word)
        for word in fr:
            fr_vocab.add_word(word)
        pairs.append(TranslationPair(en, fr))
    return TranslationDataset(en_vocab, fr_vocab, pairs), en_vocab, fr_vocab


def smoke_iterate(dataset, batch_size=32):
    loader = get_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=42)
    batches = 0
    padded_tokens = 0
    for batch in loader:
        batches += 1
        assert batch["src"].size(0) <= batch_size
        padded_tokens += (batch["src"] == 0).sum().item()
        if batches % 5 == 0:
            print(f"saw {batches} batches so far")
    print(f"iterated {batches} batches with {padded_tokens} padded source tokens")
    return batches


if __name__ == "__main__":
    dataset, en_vocab, fr_vocab = build_small_dataset()
    count = smoke_iterate(dataset)
    print(f"done. {count} batches. no crashes.")
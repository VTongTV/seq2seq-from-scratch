import json

from data.vocabulary import Vocabulary


def save_vocab(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(vocab.idx2word.items()), f, ensure_ascii=False)


def load_vocab(path):
    vocab = Vocabulary()
    with open(path, encoding="utf-8") as f:
        for idx, word in json.load(f):
            vocab.word2idx[word] = idx
            vocab.idx2word[idx] = word
    return vocab
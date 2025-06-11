import json
from collections import Counter

from data.vocabulary import Vocabulary


def build_vocabulary(token_files, max_size=None):
    counter = Counter()
    for path in token_files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                counter.update(line.split())
    vocab = Vocabulary()
    for word, _ in counter.most_common(max_size):
        vocab.add_word(word)
    return vocab


def save_vocab_json(vocab, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(list(vocab.idx2word.items()), f, ensure_ascii=False)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-size", type=int, default=None)
    args = parser.parse_args()
    vocab = build_vocabulary(args.input, args.max_size)
    save_vocab_json(vocab, args.output)


if __name__ == "__main__":
    main()
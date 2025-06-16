import argparse

from data.dataset import TranslationPair
from data.tokens import EOS_TOKEN
from utils.paths import DATA_DIR


def tokenize_en(text):
    return text.lower().strip().split() + [EOS_TOKEN]


def tokenize_fr(text):
    return text.lower().replace("'", " ' ").split() + [EOS_TOKEN]


def load_pairs(path, limit=None):
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            en, fr, _ = line.strip().split("\t")
            pairs.append(TranslationPair(tokenize_en(en), tokenize_fr(fr)))
            if limit is not None and len(pairs) >= limit:
                break
    return pairs


def write_tokenized(pairs, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for pair in pairs:
            f.write(" ".join(pair.src_tokens) + "\t" + " ".join(pair.tgt_tokens) + "\n")


def preprocess(input_path, output_path, limit=None):
    pairs = load_pairs(input_path, limit)
    write_tokenized(pairs, output_path)
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(DATA_DIR / "tatoeba" / "tatoeba_en_fr.txt"))
    parser.add_argument("--output", default=str(DATA_DIR / "processed" / "train.txt"))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    pairs = preprocess(args.input, args.output, args.limit)
    print(f"tokenized {len(pairs)} pairs")


if __name__ == "__main__":
    main()
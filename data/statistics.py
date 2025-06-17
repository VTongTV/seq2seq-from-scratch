import argparse


def report_statistics(pairs_path, src_vocab_path=None, tgt_vocab_path=None):
    with open(pairs_path, encoding="utf-8") as f:
        lines = f.readlines()
    print(f"pairs: {len(lines)}")
    src_lengths = []
    tgt_lengths = []
    for line in lines:
        src, tgt = line.strip().split("\t")
        src_lengths.append(len(src.split()))
        tgt_lengths.append(len(tgt.split()))
    print(f"avg source length: {sum(src_lengths) / len(src_lengths):.2f}")
    print(f"avg target length: {sum(tgt_lengths) / len(tgt_lengths):.2f}")
    print(f"max source length: {max(src_lengths)}")
    print(f"max target length: {max(tgt_lengths)}")
    if src_vocab_path:
        print(f"source vocab entries: {sum(1 for _ in open(src_vocab_path, encoding='utf-8'))}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", required=True)
    parser.add_argument("--src-vocab", default=None)
    parser.add_argument("--tgt-vocab", default=None)
    args = parser.parse_args()
    report_statistics(args.pairs, args.src_vocab, args.tgt_vocab)


if __name__ == "__main__":
    main()
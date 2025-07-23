import argparse


def get_infer_args():
    parser = argparse.ArgumentParser(description="decode translations with the seq2seq model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--beam-size", type=int, default=12)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--src-vocab-size", type=int, default=160000)
    parser.add_argument("--tgt-vocab-size", type=int, default=80000)
    parser.add_argument("--embedding-size", type=int, default=1000)
    parser.add_argument("--hidden-size", type=int, default=1000)
    parser.add_argument("--num-layers", type=int, default=4)
    return parser.parse_args()
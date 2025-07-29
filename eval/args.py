import argparse


def get_eval_args():
    parser = argparse.ArgumentParser(description="evaluate the seq2seq model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--references", type=str, default=None)
    parser.add_argument("--translations", type=str, default=None)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--src-vocab-size", type=int, default=160000)
    parser.add_argument("--tgt-vocab-size", type=int, default=80000)
    parser.add_argument("--embedding-size", type=int, default=1000)
    parser.add_argument("--hidden-size", type=int, default=1000)
    parser.add_argument("--num-layers", type=int, default=4)
    return parser.parse_args()
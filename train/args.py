import argparse


def get_train_args():
    parser = argparse.ArgumentParser(description="train the seq2seq model")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.7)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--config", choices=["small", "medium", "full"], default="small")
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()
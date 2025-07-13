import argparse

from model.factory import create_model, default_config
from model import configs
from model.loss import cross_entropy_with_padding
from train.optimizer import make_sgd_optimizer
from train.checkpoint import save_checkpoint
from train.args import get_train_args


def main():
    args = get_train_args()
    cfg = getattr(configs, args.config + "_config")()
    model = create_model(cfg, reverse=args.reverse)
    optimizer = make_sgd_optimizer(model, lr=args.lr)
    criterion = cross_entropy_with_padding
    print("model ready", args.config, "reverse", args.reverse)


if __name__ == "__main__":
    main()
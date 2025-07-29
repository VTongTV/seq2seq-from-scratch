import torch

from eval.bleu import bleu
from eval.args import get_eval_args
from eval.perplexity import test_perplexity
from model.factory import ModelConfig, create_model


def main():
    args = get_eval_args()
    config = ModelConfig(
        src_vocab_size=args.src_vocab_size,
        tgt_vocab_size=args.tgt_vocab_size,
        embedding_size=args.embedding_size,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
    )
    model = create_model(config, reverse=args.reverse)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    print("loaded", args.checkpoint)


if __name__ == "__main__":
    main()
import torch

from infer.args import get_infer_args
from infer.beam_search import beam_search
from infer.greedy import greedy_decode
from model.factory import ModelConfig, create_model


def main():
    args = get_infer_args()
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
    print("model loaded from", args.checkpoint)
    print("ready for translation. beam size", args.beam_size)


if __name__ == "__main__":
    main()
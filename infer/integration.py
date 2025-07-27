import torch

from data.smoke_test_batch import build_small_dataset
from infer.beam_search import beam_search
from infer.greedy import greedy_decode
from model.factory import ModelConfig, create_model
from model.loss import cross_entropy_with_padding
from train.optimizer import make_sgd_optimizer
from train.train_step import train_step
from data.dataloader import get_dataloader


def inference_integration(steps=5):
    dataset, en_vocab, fr_vocab = build_small_dataset()
    config = ModelConfig(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(fr_vocab),
        embedding_size=32,
        hidden_size=64,
        num_layers=4,
    )
    model = create_model(config, reverse=True)
    optimizer = make_sgd_optimizer(model, lr=0.5)
    loader = get_dataloader(dataset, batch_size=16, shuffle=True, seed=3)
    for _ in range(steps):
        batch = next(iter(loader))
        train_step(model, batch, optimizer, cross_entropy_with_padding, batch_size=16)
    model.eval()
    source = batch["src"][:1]
    hyps = beam_search(model, source, beam_size=4, max_len=20)
    greedy = greedy_decode(model, source, max_len=20)
    assert len(hyps) == 4
    assert greedy.size(0) == 1
    print(f"inference integration passed. greedy {greedy[0].tolist()}")


if __name__ == "__main__":
    inference_integration()
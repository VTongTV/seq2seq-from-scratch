import torch

from data.dataloader import get_dataloader
from data.smoke_test_batch import build_small_dataset
from model.factory import ModelConfig, create_model
from model.loss import cross_entropy_with_padding
from train.optimizer import make_sgd_optimizer
from train.train_step import train_step


def overfit_single_batch(steps=30, batch_size=32):
    dataset, en_vocab, fr_vocab = build_small_dataset()
    config = ModelConfig(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(fr_vocab),
        embedding_size=64,
        hidden_size=128,
        num_layers=4,
    )
    model = create_model(config, reverse=True)
    optimizer = make_sgd_optimizer(model, lr=0.1)
    loader = get_dataloader(dataset, batch_size=32, shuffle=True, seed=1)
    batch = next(iter(loader))
    first_loss = None
    for _ in range(steps):
        loss = train_step(model, batch, optimizer, cross_entropy_with_padding, batch_size)
        if first_loss is None:
            first_loss = loss
    assert loss < first_loss, "loss did not drop on a single batch"
    print(f"overfit test passed. loss {first_loss:.4f} to {loss:.4f}")


if __name__ == "__main__":
    overfit_single_batch()
import torch

from data.dataloader import get_dataloader
from data.smoke_test_batch import build_small_dataset
from model.factory import ModelConfig, create_model
from model.loss import cross_entropy_with_padding
from train.optimizer import make_sgd_optimizer
from train.scheduler import HalvingScheduler
from train.train_epoch import train_epoch
from train.val_loss import val_loss
from train.val_ppl import val_perplexity


def train_infrastructure_integration(epochs=4, batch_size=16):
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
    scheduler = HalvingScheduler(optimizer)
    loader = get_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=7)
    losses = []
    for epoch in range(epochs):
        loss = train_epoch(model, loader, optimizer, cross_entropy_with_padding, batch_size)
        losses.append(loss)
        scheduler.step(epoch)
    assert loss < 6.0, "training did not reduce loss"
    ppl = val_perplexity(model, loader, cross_entropy_with_padding)
    print(f"integration passed. losses {[f'{l:.3f}' for l in losses]} ppl {ppl:.3f}")


if __name__ == "__main__":
    train_infrastructure_integration()
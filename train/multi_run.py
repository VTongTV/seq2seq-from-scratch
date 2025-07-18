import os

from model.factory import create_model
from train.checkpoint import save_checkpoint
from train.optimizer import make_sgd_optimizer
from train.train_step import train_step


def run_once(config, dataloader, run_index, out_dir, epochs=8, lr=0.7, criterion=None):
    if criterion is None:
        from model.loss import cross_entropy_with_padding
        criterion = cross_entropy_with_padding
    model = create_model(config, reverse=True)
    optimizer = make_sgd_optimizer(model, lr=lr)
    for _ in range(epochs):
        for batch in dataloader:
            src, decoder_input, target = batch["src"], batch["decoder_input"], batch["tgt"]
            train_step(model, (src, decoder_input, target), optimizer, criterion)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"run_{run_index}.pt")
    save_checkpoint(model, optimizer, epochs, 0.0, path)
    return path


def run_ensemble(config, dataloader, runs, out_dir):
    paths = []
    for i in range(runs):
        paths.append(run_once(config, dataloader, i, out_dir))
    return paths
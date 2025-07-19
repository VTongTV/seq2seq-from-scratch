from data.dataloader import get_dataloader
from data.smoke_test_batch import build_small_dataset
from model.factory import ModelConfig, create_model
from model.loss import cross_entropy_with_padding
from train.optimizer import make_sgd_optimizer
from train.train_epoch import train_epoch


def dry_run(epochs=2, batch_size=32):
    dataset, en_vocab, fr_vocab = build_small_dataset()
    config = ModelConfig(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(fr_vocab),
        embedding_size=32,
        hidden_size=32,
        num_layers=4,
    )
    model = create_model(config, reverse=True)
    optimizer = make_sgd_optimizer(model, lr=0.7)
    loader = get_dataloader(dataset, batch_size=batch_size, shuffle=True, seed=42)
    for _ in range(epochs):
        mean_loss = train_epoch(model, loader, optimizer, cross_entropy_with_padding, batch_size)
        print(f"epoch loss {mean_loss:.4f}")
    print("dry run passed")


if __name__ == "__main__":
    dry_run()
from data.smoke_test_batch import build_small_dataset, smoke_iterate
from model.factory import ModelConfig, create_model


def get_smoke_config(en_vocab, fr_vocab):
    return ModelConfig(
        src_vocab_size=len(en_vocab),
        tgt_vocab_size=len(fr_vocab),
        embedding_size=32,
        hidden_size=32,
        num_layers=4,
    )


def smoke_test():
    dataset, en_vocab, fr_vocab = build_small_dataset()
    model = create_model(get_smoke_config(en_vocab, fr_vocab), reverse=True)
    model.train()
    count = smoke_iterate(dataset)
    assert count > 0
    print("smoke test passed")


if __name__ == "__main__":
    smoke_test()
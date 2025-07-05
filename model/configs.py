from model.config import ModelConfig


def small_config():
    return ModelConfig(
        src_vocab_size=5000,
        tgt_vocab_size=5000,
        embedding_size=64,
        hidden_size=128,
        num_layers=4,
    )


def medium_config():
    return ModelConfig(
        src_vocab_size=30000,
        tgt_vocab_size=30000,
        embedding_size=256,
        hidden_size=512,
        num_layers=4,
    )


def full_config():
    return ModelConfig(
        src_vocab_size=160000,
        tgt_vocab_size=80000,
        embedding_size=1000,
        hidden_size=1000,
        num_layers=4,
    )
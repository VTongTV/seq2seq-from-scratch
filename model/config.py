from dataclasses import dataclass

from config import EMBEDDING_SIZE, HIDDEN_SIZE, INPUT_VOCAB_SIZE, NUM_LAYERS, OUTPUT_VOCAB_SIZE


@dataclass
class ModelConfig:
    src_vocab_size: int = INPUT_VOCAB_SIZE
    tgt_vocab_size: int = OUTPUT_VOCAB_SIZE
    embedding_size: int = EMBEDDING_SIZE
    hidden_size: int = HIDDEN_SIZE
    num_layers: int = NUM_LAYERS

    def __post_init__(self):
        assert self.num_layers >= 1
        assert self.hidden_size > 0
        assert self.embedding_size > 0
        assert self.src_vocab_size > 0
        assert self.tgt_vocab_size > 0
from config import HIDDEN_SIZE, INPUT_VOCAB_SIZE, NUM_LAYERS, OUTPUT_VOCAB_SIZE


def validate_config():
    assert NUM_LAYERS >= 4, "paper uses deep 4-layer lstms"
    assert HIDDEN_SIZE > 0, "hidden size must be positive"
    assert INPUT_VOCAB_SIZE > 0, "input vocab size must be positive"
    assert OUTPUT_VOCAB_SIZE > 0, "output vocab size must be positive"
    return True
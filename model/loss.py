import torch.nn as nn

from data.tokens import PAD


def cross_entropy_with_padding(logits, targets, ignore_index=PAD):
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        targets.reshape(-1),
        ignore_index=ignore_index,
    )
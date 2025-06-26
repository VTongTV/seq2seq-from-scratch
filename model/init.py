import torch.nn as nn

from config import INIT_RANGE


def uniform_init(module):
    for name, param in module.named_parameters():
        if "weight" in name:
            param.data.uniform_(-INIT_RANGE, INIT_RANGE)
        elif "bias" in name:
            param.data.zero_()
    return module
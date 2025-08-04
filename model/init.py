import torch.nn as nn

from config import INIT_RANGE


def uniform_init(module):
    for param in module.parameters():
        param.data.uniform_(-INIT_RANGE, INIT_RANGE)
    return module
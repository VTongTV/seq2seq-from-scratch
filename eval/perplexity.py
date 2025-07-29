import math

import torch

from train.val_loss import val_loss


def test_perplexity(model, dataloader, criterion):
    loss = val_loss(model, dataloader, criterion)
    return math.exp(loss)
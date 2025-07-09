import torch

from train.val_loss import val_loss


def val_perplexity(model, dataloader, criterion):
    loss = val_loss(model, dataloader, criterion)
    return float(torch.exp(torch.tensor(loss)))
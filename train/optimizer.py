import torch.optim as optim

from config import LEARNING_RATE


def make_sgd_optimizer(model, lr=LEARNING_RATE):
    return optim.SGD(model.parameters(), lr=lr)
import torch


def check_gradient_flow(model):
    dead = []
    for name, param in model.named_parameters():
        if param.grad is None:
            dead.append(name)
        elif torch.all(param.grad == 0):
            dead.append(name)
    return dead
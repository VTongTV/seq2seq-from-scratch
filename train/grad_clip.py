import torch


def normalize_gradients(model, batch_size):
    for param in model.parameters():
        if param.grad is not None:
            param.grad.data.div_(batch_size)


def clip_gradient_norm(model, max_norm):
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
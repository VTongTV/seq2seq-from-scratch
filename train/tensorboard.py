import torch


def tensorboard_loss(writer, tag, value, step):
    writer.add_scalar(tag, value, step)


def tensorboard_grad_norm(model, step):
    total = 0.0
    for param in model.parameters():
        if param.grad is not None:
            total += param.grad.norm().item() ** 2
    return total ** 0.5


def tensorboard_grad_norm_before_after(writer, model, step, norm_before, norm_after):
    writer.add_scalars("grad_norm", {
        "before_clip": norm_before,
        "after_clip": norm_after,
    }, step)
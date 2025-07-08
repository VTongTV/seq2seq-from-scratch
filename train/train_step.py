import torch

from train.grad_clip import clip_gradient_norm, normalize_gradients


def train_step(model, batch, optimizer, criterion, batch_size=128, max_grad_norm=5.0):
    model.train()
    model.zero_grad()
    src, decoder_input, target = batch
    logits = model(src, decoder_input)
    loss = criterion(logits, target)
    loss.backward()
    normalize_gradients(model, batch_size)
    clip_gradient_norm(model, max_grad_norm)
    optimizer.step()
    return loss.item()
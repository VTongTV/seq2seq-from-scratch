import torch


@torch.no_grad()
def sentence_embedding(model, source):
    h, _ = model.encoder(source)[1]
    return h[-1, 0].cpu()
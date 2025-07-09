import torch


def val_loss(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            src, decoder_input, target = batch
            logits = model(src, decoder_input)
            total_loss += criterion(logits, target).item()
            num_batches += 1
    return total_loss / num_batches
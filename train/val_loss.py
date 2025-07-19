import torch


def val_loss(model, dataloader, criterion):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            logits = model(batch["src"], batch["decoder_input"])
            loss = criterion(logits[:, :-1], batch["tgt"])
            total_loss += loss.item()
            num_batches += 1
    return total_loss / num_batches
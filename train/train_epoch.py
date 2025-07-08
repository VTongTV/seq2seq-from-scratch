def train_epoch(model, dataloader, optimizer, criterion, batch_size, max_grad_norm=5.0):
    from train.train_step import train_step

    total_loss = 0.0
    num_batches = 0
    for batch in dataloader:
        total_loss += train_step(model, batch, optimizer, criterion, batch_size, max_grad_norm)
        num_batches += 1
    return total_loss / num_batches
from train.scheduler import HalvingScheduler
from train.train_epoch import train_epoch


def train_loop(model, train_loader, val_loader, optimizer, criterion, batch_size, epochs, val_fn=None):
    scheduler = HalvingScheduler(optimizer)
    history = []
    for epoch in range(1, epochs + 1):
        scheduler.step(epoch)
        train_loss = train_epoch(model, train_loader, optimizer, criterion, batch_size)
        entry = {"epoch": epoch, "train_loss": train_loss, "lr": scheduler.lr_at(epoch)}
        if val_fn is not None:
            entry["val_loss"] = val_fn(model, val_loader)
        history.append(entry)
    return history
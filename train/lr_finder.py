import torch


class LRFinder:
    def __init__(self, model, criterion, optimizer_factory, start_lr=1e-7, end_lr=1.0):
        self.model = model
        self.criterion = criterion
        self.optimizer_factory = optimizer_factory
        self.start_lr = start_lr
        self.end_lr = end_lr

    def find(self, dataloader, steps=100):
        lrs = []
        losses = []
        self.model.train()
        for step in range(steps):
            fraction = step / steps
            lr = self.start_lr * (self.end_lr / self.start_lr) ** fraction
            optimizer = self.optimizer_factory(self.model, lr)
            batch = next(iter(dataloader))
            optimizer.zero_grad()
            logits = self.model(batch["src"], batch["decoder_input"])
            loss = self.criterion(logits, batch["tgt"])
            loss.backward()
            optimizer.step()
            lrs.append(lr)
            losses.append(loss.item())
        return lrs, losses
from config import LR_DECAY_START_EPOCH, LR_HALFLIFE_EPOCHS, LEARNING_RATE


class HalvingScheduler:
    def __init__(self, optimizer, lr=LEARNING_RATE):
        self.optimizer = optimizer
        self.initial_lr = lr

    def lr_at(self, epoch):
        if epoch < LR_DECAY_START_EPOCH:
            return self.initial_lr
        halves = (epoch - LR_DECAY_START_EPOCH) / LR_HALFLIFE_EPOCHS
        return self.initial_lr * (0.5 ** halves)

    def step(self, epoch):
        lr = self.lr_at(epoch)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr
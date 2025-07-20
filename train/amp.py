import torch


def make_amp_context(enabled=True):
    if not enabled or not torch.cuda.is_available():
        return _DummyCtx()
    from torch.cuda.amp import autocast, GradScaler
    return _AmpCtx(GradScaler())


class _DummyCtx:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def scale_backward(self, loss):
        loss.backward()

    def step(self, optimizer):
        optimizer.step()


class _AmpCtx:
    def __init__(self, scaler):
        self.scaler = scaler

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def scale_backward(self, loss):
        self.scaler.scale(loss).backward()

    def step(self, optimizer):
        self.scaler.step(optimizer)
        self.scaler.update()
import torch

from data.tokens import PAD


class ReverseMode:
    def __init__(self, enabled=True):
        self.enabled = enabled

    def __call__(self, batch):
        if not self.enabled:
            return batch
        src = batch["src"]
        lengths = batch["src_len"]
        max_len = src.size(1)
        idx = torch.arange(max_len - 1, -1, -1, device=src.device)
        rev = src[:, idx]
        for i in range(src.size(0)):
            length = lengths[i].item()
            rev[i] = torch.cat([
                rev[i, max_len - length:],
                torch.full((max_len - length,), PAD, dtype=torch.long, device=src.device),
            ])
        batch["src"] = rev
        return batch
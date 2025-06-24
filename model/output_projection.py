import torch.nn as nn


class OutputProjection(nn.Module):
    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, vocab_size)

    def forward(self, hidden):
        return self.linear(hidden)
import torch.nn as nn

from config import INIT_RANGE


class Embedding(nn.Module):
    def __init__(self, vocab_size, embedding_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.weight.data.uniform_(-INIT_RANGE, INIT_RANGE)

    def forward(self, input_ids):
        return self.embedding(input_ids)
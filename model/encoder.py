import torch.nn as nn

from model.embedding import Embedding
from model.lstm_stack import LSTMStack


class EncoderLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = Embedding(vocab_size, embedding_size)
        self.lstm = LSTMStack(embedding_size, hidden_size, num_layers)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids)
        output, (h, c) = self.lstm(embedded.transpose(0, 1))
        context = (h, c)
        return output, context
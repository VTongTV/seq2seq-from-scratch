import torch
import torch.nn as nn

from model.lstm_stack import LSTMStack


class BidirectionalEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.fwd_lstm = LSTMStack(embedding_size, hidden_size, num_layers)
        self.rev_lstm = LSTMStack(embedding_size, hidden_size, num_layers)

    def forward(self, input_ids):
        embedded = self.embedding(input_ids).transpose(0, 1)
        fwd_output, (fwd_h, fwd_c) = self.fwd_lstm(embedded)
        rev_output, (rev_h, rev_c) = self.rev_lstm(embedded.flip(0))
        h = torch.cat([fwd_h, rev_h], dim=2)
        c = torch.cat([fwd_c, rev_c], dim=2)
        return torch.cat([fwd_output, rev_output.flip(0)], dim=2), (h, c)
import torch.nn as nn


class DropoutEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers, dropout=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embedding_size, hidden_size, num_layers, dropout=dropout)

    def forward(self, input_ids):
        embedded = self.dropout(self.embedding(input_ids)).transpose(0, 1)
        output, (h, c) = self.lstm(embedded)
        return output, (h, c)
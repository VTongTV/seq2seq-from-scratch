import torch
import torch.nn as nn

from model.embedding import Embedding
from model.lstm_stack import LSTMStack


class DecoderLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers, output_size=None):
        super().__init__()
        self.output_size = output_size if output_size is not None else vocab_size
        self.embedding = Embedding(vocab_size, embedding_size)
        self.lstm = LSTMStack(embedding_size, hidden_size, num_layers)
        self.out_proj = nn.Linear(hidden_size, self.output_size)

    def forward(self, decoder_input, state):
        embedded = self.embedding(decoder_input)
        output, (h, c) = self.lstm(embedded.transpose(0, 1), state)
        logits = self.out_proj(output)
        return logits.transpose(0, 1), (h, c)
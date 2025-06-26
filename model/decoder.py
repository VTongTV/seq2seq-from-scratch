import torch
import torch.nn as nn

from data.tokens import EOS
from model.embedding import Embedding
from model.lstm_stack import LSTMStack


class DecoderLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers, output_size=None, tie_weights=False):
        super().__init__()
        self.output_size = output_size if output_size is not None else vocab_size
        self.tie_weights = tie_weights
        self.embedding = Embedding(vocab_size, embedding_size)
        self.lstm = LSTMStack(embedding_size, hidden_size, num_layers)
        self.out_proj = nn.Linear(hidden_size, self.output_size)
        if tie_weights:
            self.out_proj.weight = self.embedding.embedding.weight

    def forward(self, decoder_input, state):
        embedded = self.embedding(decoder_input)
        output, (h, c) = self.lstm(embedded.transpose(0, 1), state)
        logits = self.out_proj(output)
        return logits.transpose(0, 1), (h, c)

    def decode(self, start_token, state, max_len=100):
        h, c = state
        token = torch.full((h.size(1), 1), start_token, dtype=torch.long, device=h.device)
        outputs = []
        for _ in range(max_len):
            embedded = self.embedding(token)
            output, (h, c) = self.lstm(embedded.transpose(0, 1), (h, c))
            logits = self.out_proj(output).squeeze(0)
            token = logits.argmax(dim=1).unsqueeze(1)
            outputs.append(token)
            if (token == EOS).all():
                break
        return torch.cat(outputs, dim=1)
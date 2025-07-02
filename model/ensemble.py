import torch
import torch.nn as nn

from model.seq2seq import Seq2SeqModel


class EnsembleModel(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, src, decoder_input):
        log_probs = []
        for model in self.models:
            logits = model(src, decoder_input)
            log_probs.append(torch.log_softmax(logits, dim=-1))
        return torch.stack(log_probs, dim=0).mean(dim=0)
from collections import namedtuple

import torch
from torch.utils.data import Dataset

from data.tokens import UNK

TranslationPair = namedtuple("TranslationPair", "src_tokens tgt_tokens")


class TranslationDataset(Dataset):
    def __init__(self, src_vocab, tgt_vocab, pairs, reverse=False):
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.reverse = reverse
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src_tokens, tgt_tokens = self.pairs[idx]
        src_ids = [self.src_vocab.lookup(t) for t in src_tokens]
        tgt_ids = [self.tgt_vocab.lookup(t) for t in tgt_tokens]
        if self.reverse:
            src_ids = src_ids[::-1]
        return {
            "src": torch.tensor(src_ids, dtype=torch.long),
            "tgt": torch.tensor(tgt_ids, dtype=torch.long),
        }
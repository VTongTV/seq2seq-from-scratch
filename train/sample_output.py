import torch

from data.tokens import EOS


@torch.no_grad()
def sample_translation(model, source, vocab, max_len=30):
    source = source.unsqueeze(0)
    ids = model.translate(source, max_len=max_len)[0]
    words = []
    for idx in ids.tolist():
        if idx == EOS:
            break
        words.append(vocab.idx2word.get(idx, "<unk>"))
    return " ".join(words)
import torch

from infer.beam_search import beam_search
from data.tokens import EOS


@torch.no_grad()
def translate_text(model, vocab, text, tokenize, beam_size=12, max_len=100):
    tokens = tokenize(text)
    ids = torch.tensor([vocab.lookup(t) for t in tokens], dtype=torch.long).unsqueeze(0)
    hyps = beam_search(model, ids, beam_size=beam_size, max_len=max_len)
    best = hyps[0]
    words = []
    for token in best.tokens:
        if token == EOS:
            break
        words.append(vocab.idx2word.get(token, "<unk>"))
    return " ".join(words)


def interactive(model, src_vocab, tgt_vocab, tokenize, beam_size=12):
    print("type a sentence. q to quit.")
    while True:
        text = input("> ").strip()
        if text in ("q", "quit"):
            break
        translation = translate_text(model, tgt_vocab, text, tokenize, beam_size)
        print(translation)
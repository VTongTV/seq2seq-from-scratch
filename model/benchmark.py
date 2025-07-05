import time

import torch


def benchmark_forward(model, src_vocab=100, tgt_vocab=50, batch_size=32, seq_len=30, repeats=20):
    src = torch.randint(0, src_vocab, (batch_size, seq_len), dtype=torch.long)
    decoder_input = torch.randint(0, tgt_vocab, (batch_size, seq_len), dtype=torch.long)
    model.eval()
    with torch.no_grad():
        for _ in range(repeats):
            model(src, decoder_input)
        start = time.time()
        for _ in range(repeats):
            model(src, decoder_input)
        elapsed = time.time() - start
    words = batch_size * seq_len * repeats
    return elapsed / repeats, words / elapsed
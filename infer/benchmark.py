import time

import torch

from infer.batch_translate import translate_batch


@torch.no_grad()
def benchmark_decode(model, sources, beam_size=12, max_len=100):
    model.eval()
    start = time.time()
    translate_batch(model, sources, beam_size=beam_size, max_len=max_len)
    elapsed = time.time() - start
    sentences = sources.size(0)
    return {
        "sentences": sentences,
        "seconds": elapsed,
        "sentences_per_second": sentences / elapsed if elapsed else 0.0,
    }
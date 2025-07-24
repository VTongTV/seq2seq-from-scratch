import torch

from infer.beam_search import beam_search


@torch.no_grad()
def translate_batch(model, sources, beam_size=12, max_len=100):
    translations = []
    for i in range(sources.size(0)):
        single = sources[i].unsqueeze(0)
        hyps = beam_search(model, single, beam_size=beam_size, max_len=max_len)
        best = hyps[0]
        translations.append(best.tokens if best else [])
    return translations
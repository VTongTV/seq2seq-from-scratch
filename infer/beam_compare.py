from infer.beam_search import beam_search


def compare_beam_sizes(model, source, sizes=(1, 2, 5, 12), max_len=100):
    rows = []
    for size in sizes:
        hyps = beam_search(model, source, beam_size=size, max_len=max_len)
        best = hyps[0]
        rows.append((size, best.log_prob, best.tokens))
    return rows
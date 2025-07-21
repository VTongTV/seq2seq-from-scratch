from infer.beam_search import beam_search


def length_norm(log_prob, length, alpha=0.6):
    if length == 0:
        return log_prob
    return log_prob / (length ** alpha)


def beam_search_length_norm(model, source, beam_size=12, max_len=100, alpha=0.6):
    hyps = beam_search(model, source, beam_size, max_len)
    scored = []
    for hyp in hyps:
        tokens = [t for t in hyp.tokens if t != 1]
        scored.append((length_norm(hyp.log_prob, len(tokens), alpha), hyp))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored
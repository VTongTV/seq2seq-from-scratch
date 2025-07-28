import math
from collections import Counter

from eval.sentence_bleu import ngram_count


def corpus_bleu(references, candidates, max_n=4):
    match_n = {n: 0 for n in range(1, max_n + 1)}
    total_n = {n: 0 for n in range(1, max_n + 1)}
    ref_len = 0
    cand_len = 0
    for reference, candidate in zip(references, candidates):
        ref_len += len(reference)
        cand_len += len(candidate)
        for n in range(1, max_n + 1):
            ref_counts = ngram_count(reference, n)
            cand_counts = ngram_count(candidate, n)
            for ngram, count in cand_counts.items():
                match_n[n] += min(count, ref_counts.get(ngram, 0))
                total_n[n] += count
    precisions = []
    for n in range(1, max_n + 1):
        if total_n[n] == 0:
            precisions.append(0.0)
        else:
            precisions.append(match_n[n] / total_n[n])
    if cand_len == 0:
        return 0.0
    if cand_len > ref_len:
        brevity = 1.0
    else:
        brevity = math.exp(1 - ref_len / cand_len)
    if 0.0 in precisions:
        return 0.0
    return 100.0 * brevity * (precisions[0] * precisions[1] * precisions[2] * precisions[3]) ** 0.25
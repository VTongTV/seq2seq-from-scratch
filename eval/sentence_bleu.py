from collections import Counter


def ngram_count(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_single(reference, candidate, max_n=4):
    candidate_ngrams = Counter()
    matches = Counter()
    for n in range(1, max_n + 1):
        ref_counts = ngram_count(reference, n)
        cand_counts = ngram_count(candidate, n)
        for ngram, count in cand_counts.items():
            candidate_ngrams[n] += count
            matches[n] += min(count, ref_counts.get(ngram, 0))
    precisions = []
    for n in range(1, max_n + 1):
        total = sum(ngram_count(candidate, n).values())
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(matches[n] / total)
    brevity = min(1.0, len(reference) / len(candidate)) if len(candidate) > 0 else 0.0
    if 0.0 in precisions:
        return 0.0
    return brevity * (precisions[0] * precisions[1] * precisions[2] * precisions[3]) ** 0.25
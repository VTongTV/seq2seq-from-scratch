from eval.corpus_bleu import corpus_bleu


def bleu(references, candidates):
    return corpus_bleu(references, candidates)
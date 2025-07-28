import math

from eval.bleu import bleu
from eval.corpus_bleu import corpus_bleu
from eval.sentence_bleu import bleu_single


def test_bleu_identical_sentences_is_100():
    refs = [["the", "cat", "sits", "on", "the", "mat", "today"]]
    cands = [["the", "cat", "sits", "on", "the", "mat", "today"]]
    assert abs(bleu(refs, cands) - 100.0) < 1e-6


def test_bleu_totally_different_sentences_is_zero():
    refs = [["the", "cat", "sits", "on", "the", "mat"]]
    cands = [["a", "dog", "runs", "in", "the", "park"]]
    assert bleu(refs, cands) == 0.0


def test_bleu_partial_match_is_between():
    refs = [["the", "cat", "sits", "on", "the", "mat", "today"]]
    cands = [["the", "cat", "sits", "on", "the", "mat", "now"]]
    score = bleu(refs, cands)
    assert 0.0 < score < 100.0


def test_corpus_brevity_penalty_lowers_score():
    refs = [["one", "two", "three", "four", "five", "six", "seven", "eight"]]
    cands = [["one", "two", "three", "four"]]
    assert bleu(refs, cands) < 100.0


def test_single_bleu_identical_is_one():
    ref = ["the", "cat", "sits", "on", "the", "mat"]
    cand = ["the", "cat", "sits", "on", "the", "mat"]
    assert abs(bleu_single(ref, cand) - 1.0) < 1e-6


def test_corpus_bleu_matches_bleu_wrapper():
    refs = [["the", "cat", "sits", "on", "the", "mat", "today"]]
    cands = [["the", "cat", "sits", "on", "the", "mat", "now"]]
    assert corpus_bleu(refs, cands) == bleu(refs, cands)
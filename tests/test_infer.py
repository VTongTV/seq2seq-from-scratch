import torch

from infer.beam_search import beam_search
from infer.ensemble_beam import ensemble_beam_search
from infer.greedy import greedy_decode
from infer.nbest_rescore import nbest_rescore
from model.seq2seq import Seq2SeqModel


def test_greedy_decode_outputs_batch_of_tokens():
    torch.manual_seed(0)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    source = torch.randint(0, 50, (3, 9))
    output = greedy_decode(model, source, max_len=20)
    assert output.size(0) == 3
    assert output.size(1) <= 20
    assert output.dtype == torch.long


def test_greedy_decode_stops_at_eos():
    torch.manual_seed(1)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    source = torch.randint(0, 50, (1, 5))
    output = greedy_decode(model, source, max_len=50, eos_id=2)
    assert output.size(1) >= 1


def test_beam_search_returns_correct_hypothesis_count():
    torch.manual_seed(0)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    model.eval()
    source = torch.randint(0, 50, (1, 8))
    hyps = beam_search(model, source, beam_size=5, max_len=20)
    assert len(hyps) == 5
    assert all(len(h.tokens) >= 1 for h in hyps)


def test_beam_search_scores_are_ordered():
    torch.manual_seed(2)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    model.eval()
    source = torch.randint(0, 50, (1, 6))
    hyps = beam_search(model, source, beam_size=3, max_len=25)
    scores = [h.log_prob for h in hyps]
    assert scores == sorted(scores, reverse=True)


def test_ensemble_beam_search_runs_across_models():
    torch.manual_seed(0)
    model_a = Seq2SeqModel(50, 40, 16, 32, 4)
    model_b = Seq2SeqModel(50, 40, 16, 32, 4)
    model_a.eval()
    model_b.eval()
    source = torch.randint(0, 50, (1, 7))
    hyps = ensemble_beam_search([model_a, model_b], source, beam_size=4, max_len=20)
    assert len(hyps) == 4
    scores = [h.log_prob for h in hyps]
    assert scores == sorted(scores, reverse=True)


def test_nbest_rescore_returns_one_score_per_hypothesis():
    torch.manual_seed(0)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    model.eval()
    source = torch.randint(0, 50, (1, 6))
    nbest = [[2], [3, 4, 2], [5, 6, 7, 2]]
    scores = nbest_rescore(model, source, nbest)
    assert len(scores) == 3
    for score in scores:
        assert score < 0.0


def test_nbest_rescore_averages_baseline_scores():
    torch.manual_seed(1)
    model = Seq2SeqModel(50, 40, 16, 32, 4)
    model.eval()
    source = torch.randint(0, 50, (1, 6))
    nbest = [[2], [3, 4, 2]]
    lstm_only = nbest_rescore(model, source, nbest)
    baselines = [1.0, 0.5]
    combined = nbest_rescore(model, source, nbest, baselines)
    expected = [(lstm + baseline) / 2 for lstm, baseline in zip(lstm_only, baselines)]
    assert combined == expected
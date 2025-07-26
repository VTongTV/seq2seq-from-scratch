from infer.beam_search import beam_search
from infer.ensemble_beam import ensemble_beam_search


def compare_single_vs_ensemble(single_model, models, source, beam_size=12, max_len=100):
    single_hyps = beam_search(single_model, source, beam_size=beam_size, max_len=max_len)
    ensemble_hyps = ensemble_beam_search(models, source, beam_size=beam_size, max_len=max_len)
    single_best = single_hyps[0]
    ensemble_best = ensemble_hyps[0]
    return {
        "single": (single_best.log_prob, single_best.tokens),
        "ensemble": (ensemble_best.log_prob, ensemble_best.tokens),
    }
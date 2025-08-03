from experiment.beam_sweep import BEAM_SWEEP
from experiment.forward_vs_reverse import FORWARD_VS_REVERSE
from infer.beam_search import beam_search_sizes


def run_beam_sweep(translate_fn, sources, sizes=None):
    sizes = sizes or BEAM_SWEEP["beam_sizes"]
    results = {}
    for size in sizes:
        results[size] = translate_fn(sources, beam_size=size)
    return results


def run_forward_vs_reverse(train_fn, config=FORWARD_VS_REVERSE):
    paths = []
    for config_name, reverse in zip(config["configs"], config["reverse"]):
        path = train_fn(config_name, reverse, config["epochs"], config["lr"], config["seed"])
        paths.append(path)
    return paths
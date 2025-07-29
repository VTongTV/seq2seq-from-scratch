from train.comparison_table import print_comparison_table


PAPER_TABLE2 = [
    ("baseline system (wmt14)", 33.30),
    ("cho et al.", 34.54),
    ("best wmt14 result", 37.0),
    ("rescoring with single forward lstm", 35.61),
    ("rescoring with single reversed lstm", 35.85),
    ("rescoring with ensemble of 5 reversed lstms", 36.5),
    ("oracle rescoring of baseline 1000-best", 45.0),
]


def print_table2():
    print_comparison_table(PAPER_TABLE2)
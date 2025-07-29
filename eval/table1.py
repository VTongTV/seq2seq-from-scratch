from train.comparison_table import print_comparison_table


PAPER_TABLE1 = [
    ("single forward lstm, beam 12", 26.17),
    ("single reversed lstm, beam 12", 30.59),
    ("ensemble of 5 reversed lstms, beam 1", 33.00),
    ("ensemble of 2 reversed lstms, beam 12", 33.27),
    ("ensemble of 5 reversed lstms, beam 2", 34.50),
    ("ensemble of 5 reversed lstms, beam 12", 34.81),
]


def print_table1():
    print_comparison_table(PAPER_TABLE1)
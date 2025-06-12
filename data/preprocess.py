from data.tokens import EOS_TOKEN


def tokenize_en(text):
    return text.lower().strip().split() + [EOS_TOKEN]
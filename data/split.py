import random


def split_pairs(pairs, val_frac=0.05, test_frac=0.05, seed=42):
    random.seed(seed)
    indices = list(range(len(pairs)))
    random.shuffle(indices)
    test_count = int(len(pairs) * test_frac)
    val_count = int(len(pairs) * val_frac)
    test_idx = indices[:test_count]
    val_idx = indices[test_count:test_count + val_count]
    train_idx = indices[test_count + val_count:]
    train = [pairs[i] for i in train_idx]
    val = [pairs[i] for i in val_idx]
    test = [pairs[i] for i in test_idx]
    return train, val, test
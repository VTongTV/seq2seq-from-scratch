def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def count_recurrent_parameters(model):
    total = 0
    for name, param in model.named_parameters():
        if "h2h" in name:
            total += param.numel()
    return total
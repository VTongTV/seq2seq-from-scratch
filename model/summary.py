from model.count import count_parameters


def print_summary(model):
    print(f"total parameters: {count_parameters(model):,}")
    for name, param in model.named_parameters():
        print(f"{name:<50} {str(tuple(param.shape)):>20} {param.numel():>12,}")
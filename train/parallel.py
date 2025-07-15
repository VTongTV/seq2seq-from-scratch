import torch
import torch.nn as nn


def wrap_data_parallel(model, device_ids=None):
    if device_ids is None:
        device_ids = list(range(torch.cuda.device_count())) or None
    if device_ids is None or len(device_ids) <= 1:
        return model
    return nn.DataParallel(model, device_ids=device_ids)
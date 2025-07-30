import numpy as np
import torch


@torch.no_grad()
def hidden_states(model, sources):
    states = []
    for i in range(sources.size(0)):
        single = sources[i].unsqueeze(0)
        h, _ = model.encoder(single)[1]
        states.append(h[-1, 0].cpu().numpy())
    return np.stack(states) if states else np.zeros((0, model.encoder.lstm.hidden_size))


def pca_project(states, n_components=2):
    mean = states.mean(axis=0)
    centered = states - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components].T
    return centered @ components, components
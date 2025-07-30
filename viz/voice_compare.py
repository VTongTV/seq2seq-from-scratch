import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from viz.pca_hidden import hidden_states, pca_project


def plot_voice_compare(model, active_sources, passive_sources, path):
    active = hidden_states(model, active_sources)
    passive = hidden_states(model, passive_sources)
    states = np.vstack([active, passive])
    projected, _ = pca_project(states)
    plt.figure()
    plt.scatter(projected[:len(active), 0], projected[:len(active), 1],
                label="active", alpha=0.7)
    plt.scatter(projected[len(active):, 0], projected[len(active):, 1],
                label="passive", alpha=0.7)
    plt.xlabel("pc1")
    plt.ylabel("pc2")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
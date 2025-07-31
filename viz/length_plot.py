import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def length_plot(length_bins, mean_bleus, path):
    plt.figure()
    plt.plot(length_bins, mean_bleus, marker="o")
    plt.xlabel("sentence length")
    plt.ylabel("bleu")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
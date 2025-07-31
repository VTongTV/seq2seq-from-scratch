import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def rarity_plot(rarity_bins, mean_bleus, path):
    plt.figure()
    plt.plot(rarity_bins, mean_bleus, marker="s")
    plt.xlabel("word rarity (log frequency)")
    plt.ylabel("bleu")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
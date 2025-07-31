import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def training_curve(csv_path, out_path):
    epochs = []
    losses = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(float(row["epoch"]))
            losses.append(float(row["loss"]))
    plt.figure()
    plt.plot(epochs, losses, marker=".")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
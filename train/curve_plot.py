import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curve(epochs, train_losses, val_losses, path):
    plt.figure()
    plt.plot(epochs, train_losses, label="train")
    if val_losses:
        plt.plot(epochs, val_losses, label="val")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
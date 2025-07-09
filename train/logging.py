import csv


class LossLogger:
    def __init__(self, path):
        self.path = path
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["epoch", "train_loss", "val_loss", "lr"])

    def log(self, entry):
        self.writer.writerow([
            entry["epoch"], entry["train_loss"],
            entry.get("val_loss", ""), entry["lr"],
        ])
        self.file.flush()

    def close(self):
        self.file.close()
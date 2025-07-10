import os

from train.checkpoint import load_checkpoint


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
    if not files:
        return None
    files.sort()
    return os.path.join(checkpoint_dir, files[-1])


def resume_from_checkpoint(model, optimizer, checkpoint_dir):
    path = find_latest_checkpoint(checkpoint_dir)
    if path is None:
        return 0, float("inf")
    epoch, best_loss = load_checkpoint(model, optimizer, path)
    return epoch, best_loss
import os

import torch


def verify_training_complete(checkpoint_dir, expected_runs):
    if not os.path.isdir(checkpoint_dir):
        return False, f"missing dir {checkpoint_dir}"
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
    if len(files) < expected_runs:
        return False, f"expected {expected_runs} runs, found {len(files)}"
    bad = []
    for f in files:
        try:
            torch.load(os.path.join(checkpoint_dir, f), map_location="cpu")
        except Exception as exc:
            bad.append((f, str(exc)))
    if bad:
        return False, f"corrupt checkpoints {bad}"
    return True, "all runs complete"
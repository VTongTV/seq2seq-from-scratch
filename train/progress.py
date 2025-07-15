import sys


def print_progress(done, total, width=40):
    if total == 0:
        return
    fraction = done / total
    filled = int(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    sys.stdout.write(f"\r[{bar}] {fraction * 100:5.1f}% ({done}/{total})")
    sys.stdout.flush()
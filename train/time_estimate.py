import time


class TimeEstimator:
    def __init__(self, total_batches):
        self.total_batches = total_batches
        self.start = None
        self.done = 0

    def start_run(self):
        self.start = time.time()
        self.done = 0

    def batch_done(self):
        self.done += 1

    def elapsed(self):
        if self.start is None:
            return 0.0
        return time.time() - self.start

    def eta(self):
        if self.done == 0:
            return None
        per_batch = self.elapsed() / self.done
        return per_batch * (self.total_batches - self.done)
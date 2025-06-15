import math
import random

from torch.utils.data import Sampler


class BucketBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, bucket_count=10, shuffle=True, seed=None):
        self.lengths = lengths
        self.batch_size = batch_size
        self.bucket_count = bucket_count
        self.shuffle = shuffle
        self.seed = seed
        self._batches = None

    def _batch_indices(self):
        if self._batches is not None:
            return self._batches
        max_len = max(self.lengths)
        bucket_size = math.ceil((max_len + 1) / self.bucket_count)
        buckets = [[] for _ in range(self.bucket_count)]
        for idx, length in enumerate(self.lengths):
            bucket_idx = min(length // bucket_size, self.bucket_count - 1)
            buckets[bucket_idx].append(idx)
        batches = []
        for bucket in buckets:
            if self.shuffle:
                random.shuffle(bucket)
            for i in range(0, len(bucket), self.batch_size):
                batches.append(bucket[i:i + self.batch_size])
        if self.shuffle:
            random.shuffle(batches)
        self._batches = batches
        return batches

    def __iter__(self):
        self._batches = None
        if self.seed is not None:
            random.seed(self.seed)
        return iter(self._batch_indices())

    def __len__(self):
        return len(self._batch_indices())
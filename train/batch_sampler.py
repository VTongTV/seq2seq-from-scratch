from torch.utils.data import BatchSampler


class LengthBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_size, drop_last=False):
        lengths = sorted(range(len(dataset)), key=lambda i: dataset.lengths()[i])
        self.lengths = lengths
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        for i in range(0, len(self.lengths), self.batch_size):
            batch = self.lengths[i:i + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size
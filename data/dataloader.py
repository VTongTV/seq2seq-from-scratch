from torch.utils.data import DataLoader

from data.bucket_sampler import BucketBatchSampler
from data.collate import collate_fn


def get_dataloader(dataset, batch_size, shuffle=True, seed=None):
    lengths = [len(dataset[i]["src"]) for i in range(len(dataset))]
    sampler = BucketBatchSampler(lengths, batch_size, shuffle=shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_fn)
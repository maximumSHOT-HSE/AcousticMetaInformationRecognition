"""Opt-in distributed loaders and exact, deduplicated validation."""
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from src.data.collators import COLLATE_TYPE
from src.data.concat_batch_sampler import ConcatDatasetBatchSampler


class IndexedValidationDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.datasets = dataset.datasets

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = dict(self.dataset[index])
        sample['_validation_index'] = (index, COLLATE_TYPE.TORCH_NO_PAD)
        return sample


class DistributedValidationBatchSampler:
    """Visit every task completely, with equal batch counts on every rank.

    DistributedSampler may repeat a few indices to equalize rank lengths;
    global sample indices allow removal of those repeats before scoring.
    """
    def __init__(self, datasets, batch_sizes, world_size, rank):
        self.samplers = [DistributedSampler(ds, world_size, rank, shuffle=False)
                         for ds in datasets]
        self.batch_sizes = batch_sizes
        self.offsets = []
        offset = 0
        for ds in datasets:
            self.offsets.append(offset)
            offset += len(ds)
        if any(size <= 0 for size in batch_sizes):
            raise ValueError('Distributed validation requires positive batch sizes')

    def __len__(self):
        return sum((len(s) + b - 1) // b for s, b in zip(self.samplers, self.batch_sizes))

    def __iter__(self):
        for sampler, size, offset in zip(self.samplers, self.batch_sizes, self.offsets):
            indices = [offset + i for i in sampler]
            for start in range(0, len(indices), size):
                yield indices[start:start + size]


def replace_batch_sampler(loader, dataset, sampler):
    kwargs = dict(dataset=dataset, batch_sampler=sampler,
                  collate_fn=loader.collate_fn, num_workers=loader.num_workers,
                  pin_memory=loader.pin_memory, timeout=loader.timeout,
                  worker_init_fn=loader.worker_init_fn,
                  persistent_workers=loader.persistent_workers)
    if loader.num_workers:
        kwargs['prefetch_factor'] = loader.prefetch_factor
        kwargs['multiprocessing_context'] = loader.multiprocessing_context
    return DataLoader(**kwargs)


def distributed_train_loader(loader, world_size, rank, seed):
    datasets = loader.dataset.datasets
    samplers = [DistributedSampler(ds, world_size, rank, seed=seed,
                                   shuffle=True, drop_last=True) for ds in datasets]
    batch_sampler = ConcatDatasetBatchSampler(
        samplers, loader.batch_sampler.batch_sizes,
        dataset_lengths=[len(ds) for ds in datasets])
    if not len(batch_sampler):
        raise ValueError('Not enough training samples for the distributed batch sizes')
    return replace_batch_sampler(loader, loader.dataset, batch_sampler)


def distributed_val_loader(loader, world_size, rank):
    sampler = DistributedValidationBatchSampler(
        loader.dataset.datasets, loader.batch_sampler.batch_sizes, world_size, rank)
    return replace_batch_sampler(loader, IndexedValidationDataset(loader.dataset), sampler)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def merge_validation_records(rank_records):
    merged, seen = {}, set()
    for records in rank_records:
        for task_id, batches in records.items():
            for indices, result in batches:
                keep = []
                for position, index in enumerate(indices):
                    key = (task_id, index)
                    if key not in seen:
                        seen.add(key)
                        keep.append(position)
                if not keep:
                    continue
                # Model validation outputs are dictionaries of batched tensors/lists.
                filtered = {k: (v[keep] if isinstance(v, torch.Tensor)
                                else [v[i] for i in keep]) for k, v in result.items()}
                merged.setdefault(task_id, []).append(filtered)
    return merged

import unittest
try:
    import torch
    from torch.utils.data import ConcatDataset, DataLoader, Dataset
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'torch is not installed')
class DistributedDataTest(unittest.TestCase):
    def test_global_offsets_and_disjoint_training_ranks(self):
        from src.data.distributed_mtl import distributed_train_loader
        from src.data.concat_batch_sampler import ConcatDatasetBatchSampler
        datasets = [list(range(43)), list(range(101))]
        dataset = ConcatDataset(datasets)
        base = DataLoader(dataset, batch_sampler=ConcatDatasetBatchSampler(
            [torch.utils.data.SequentialSampler(ds) for ds in datasets], [2, 2]))
        ranks = [distributed_train_loader(base, 8, rank, 100) for rank in range(8)]
        per_rank = [list(loader.batch_sampler) for loader in ranks]
        self.assertEqual(len({len(batches) for batches in per_rank}), 1)
        seen = set()
        for batches in per_rank:
            samples = {i for batch in batches for i in batch}
            self.assertFalse(seen & samples)
            seen |= samples
            for batch in batches:
                self.assertTrue(all(i < 43 for i in batch[:2]))
                self.assertTrue(all(43 <= i < 144 for i in batch[2:]))
        ranks[0].batch_sampler.set_epoch(1)
        self.assertNotEqual(per_rank[0], list(ranks[0].batch_sampler))

    def test_validation_covers_unequal_tasks_and_removes_padding(self):
        from src.data.distributed_mtl import DistributedValidationBatchSampler, merge_validation_records
        datasets = [list(range(3)), list(range(29))]
        ranks = []
        counts = []
        for rank in range(8):
            sampler = DistributedValidationBatchSampler(datasets, [2, 2], 8, rank)
            counts.append(len(list(sampler)))
            records = {}
            for batch in sampler:
                task = int(batch[0] >= 3)
                records.setdefault(task, []).append((batch, {'preds': torch.tensor(batch)}))
            ranks.append(records)
        self.assertEqual(len(set(counts)), 1)
        merged = merge_validation_records(ranks)
        for task, expected in [(0, list(range(3))), (1, list(range(3, 32)))]:
            actual = torch.cat([x['preds'] for x in merged[task]]).tolist()
            self.assertEqual(sorted(actual), expected)

    def test_legacy_offsets_unchanged(self):
        from src.data.concat_batch_sampler import ConcatDatasetBatchSampler
        samplers = [torch.utils.data.SequentialSampler(range(5)),
                    torch.utils.data.SequentialSampler(range(9))]
        sampler = ConcatDatasetBatchSampler(samplers, [2, 2])
        self.assertEqual(list(sampler), [[0, 1, 5, 6], [2, 3, 7, 8]])

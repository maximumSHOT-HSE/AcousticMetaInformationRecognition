from torch.utils.data import Sampler
import numpy as np


class ConcatDatasetBatchSampler(Sampler):
    
    def __init__(self, samplers, batch_sizes, epoch=0, dataset_lengths=None):
        super().__init__()        
        self.batch_sizes = batch_sizes
        self.samplers = samplers
        lengths = dataset_lengths if dataset_lengths is not None else [len(x) for x in self.samplers]
        self.offsets = [0] + np.cumsum(lengths).tolist()[:-1]
        self.epoch = epoch
        self.set_epoch(self.epoch)

    def set_epoch(self, epoch):
        if hasattr(self.samplers[0], "epoch"):
            for s in self.samplers:
                s.set_epoch(epoch)
    
    def __len__(self):
        return min([len(sampler) // batch_size for sampler, batch_size in zip(self.samplers, self.batch_sizes) if batch_size > 0])

    def __iter__(self):
        iterators = [iter(i) for i in self.samplers]
        tot_batch = []
        for _ in range(len(self)):
            for samp_idx in range(len(self.samplers)):
                c_batch = []
                while len(c_batch) < self.batch_sizes[samp_idx]:
                    c_batch.append(self.offsets[samp_idx] + next(iterators[samp_idx]))
                tot_batch.extend(c_batch)
            yield tot_batch
            tot_batch = []

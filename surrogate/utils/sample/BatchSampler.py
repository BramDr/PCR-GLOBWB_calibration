from typing import Iterable
import math

import torch
import torch.utils.data.sampler as sampler

from utils.sample.ISampler import ISampler


class BatchSampler(ISampler):

    def __init__(
        self,
        batch_size: int,
        shuffle: bool = False,
        seed: int = 19920223,
    ):
        super().__init__()

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed

        self.generator = None
        if self.shuffle:
            self.generator = torch.Generator().manual_seed(self.seed)

        self.sampler = None

    def initialize(
        self,
        tensor: torch.Tensor,
        **kwargs: torch.Tensor,
    ):
        assert self.sampler is None, "Already initialized"
        super().initialize(tensor=tensor, **kwargs)

        data_size = tensor.shape[-2]
        if self.shuffle:
            self.sampler = sampler.RandomSampler(
                data_source=range(data_size), generator=self.generator
            )
        else:
            self.sampler = sampler.SequentialSampler(
                data_source=range(data_size)
            )

    def __iter__(self) -> Iterable:
        assert self.sampler is not None, "Uninitialized"

        iter_indices = []
        indices = []
        for index in self.sampler:
            indices.append(index)
            if len(indices) == self.batch_size:
                indices = torch.tensor(indices)
                iter_indices.append(indices)
                indices = []

        if len(indices) > 0:
            indices = torch.tensor(indices)
            iter_indices.append(indices)
        self.iter = iter(iter_indices)

        return super().__iter__()

    def __next__(self) -> int:
        assert self.sampler is not None, "Uninitialized"

        try:
            indices = super().__next__()
            return indices
        except StopIteration:
            self.sampler = None
            raise StopIteration()

    def __len__(self) -> int:
        assert self.sampler is not None, "Uninitialized"
        return math.ceil(len(self.sampler) / self.batch_size)

    def __copy__(self):
        return BatchSampler(
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            seed=self.seed,
        )

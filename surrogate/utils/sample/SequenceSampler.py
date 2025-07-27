from typing import Iterable
import math

import torch
import torch.utils.data.sampler as sampler

from utils.sample.ISampler import ISampler


class SequenceSampler(ISampler):

    def __init__(
        self,
        sequence_size: int,
    ):
        super().__init__(static_kwargs=True)

        self.sequence_size = sequence_size

        self.sampler = None

    def initialize(
        self,
        tensor: torch.Tensor,
        **kwargs: torch.Tensor,
    ):
        assert self.sampler is None, "Already initialized"
        super().initialize(tensor=tensor, **kwargs)

        data_size = tensor.shape[-3]
        self.sampler = sampler.SequentialSampler(data_source=range(data_size))

    def __iter__(self) -> Iterable:
        assert self.sampler is not None, "Uninitialized"

        iter_indices = []
        indices = []
        for index in self.sampler:
            indices.append(index)
            if len(indices) == self.sequence_size:
                indices = torch.tensor(indices)
                iter_indices.append(indices)
                indices = []

        if len(indices) > 0:
            indices = torch.tensor(indices)
            iter_indices.append(indices)
        self.iter = iter(iter_indices)

        return super().__iter__()

    def __next__(self) -> torch.Tensor:
        assert self.sampler is not None, "Uninitialized"

        try:
            indices = super().__next__()
            self.current_kwargs = self.kwargs
            return indices
        except StopIteration:
            self.sampler = None
            raise StopIteration()

    def __len__(self) -> int:
        assert self.sampler is not None, "Uninitialized"
        return math.ceil(len(self.sampler) / self.sequence_size)

    def __copy__(self):
        return SequenceSampler(sequence_size=self.sequence_size)

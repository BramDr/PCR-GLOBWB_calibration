from typing import Iterable, Sized
import abc

import torch
import torch.utils.data.sampler as sampler

from utils.data.AMData import AMData


class IDataLoader(abc.ABC, Iterable[AMData], Sized):

    def __init__(
        self,
        data_source: Sized,
        shuffle: bool = False,
        seed: int = 19920223,
    ):
        self.shuffle = shuffle
        self.seed = seed

        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed)
            self.sampler = sampler.RandomSampler(
                data_source=data_source,
                generator=generator,
            )
        else:
            self.sampler = sampler.SequentialSampler(data_source=data_source)

        self.iter = None

    def __iter__(self) -> Iterable:
        self.iter = iter(self.sampler)
        return self

    def __next__(self) -> AMData:
        assert self.iter is not None, "Uninitialized"

        try:
            index = next(self.iter)
        except StopIteration:
            self.iter = None
            raise StopIteration()

        item = self._next_item(index)
        return item

    @abc.abstractmethod
    def _next_item(self, index: int) -> AMData:
        pass

    @abc.abstractmethod
    def __copy__(self):
        pass

    def __len__(self) -> int:
        return len(self.sampler)

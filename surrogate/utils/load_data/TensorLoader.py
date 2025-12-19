import copy
from typing import Sequence, Iterable, Sized

import torch
import torch.utils.data.sampler as sampler


class TensorLoader(Iterable[torch.Tensor], Sized):

    def __init__(
        self,
        tensors: Sequence[torch.Tensor],
        shuffle: bool = False,
        seed: int = 19920223,
    ):
        self.tensors = tensors
        self.shuffle = shuffle
        self.seed = seed

        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed)
            self.sampler = sampler.RandomSampler(
                data_source=tensors,
                generator=generator,
            )
        else:
            self.sampler = sampler.SequentialSampler(data_source=tensors)

        self.iter = None

    def __iter__(self) -> Iterable:
        self.iter = iter(self.sampler)
        return self

    def __next__(self) -> torch.Tensor:
        assert self.iter is not None, "Uninitialized"

        try:
            index = next(self.iter)
        except StopIteration:
            self.iter = None
            raise StopIteration()

        item = self._next_item(index)
        return item

    def _next_item(self, index: int) -> torch.Tensor:
        tensor = self.tensors[index]
        return tensor

    def __copy__(self):
        return TensorLoader(
            tensors=copy.copy(self.tensors),
            shuffle=self.shuffle,
            seed=self.seed,
        )

    def __len__(self) -> int:
        return len(self.sampler)

from typing import Iterable, Sequence, Sized
import abc

import torch


class ISampler(abc.ABC, Iterable[torch.Tensor], Sized):

    def __init__(self, static_kwargs: bool = False):
        self.static_kwargs = static_kwargs

        self.iter = None
        self.kwargs = None

        self.tracked_indices = None
        self.current_kwargs = None

    def initialize(
        self,
        tensor: torch.Tensor,
        **kwargs: torch.Tensor,
    ) -> None:
        assert self.iter is None, "Already initialized"
        self.kwargs = kwargs

        self.tracked_indices = []
        self.current_kwargs = {k: None for k in self.kwargs.keys()}

    @abc.abstractmethod
    def __iter__(self) -> Iterable:
        assert self.iter is not None, "Uninitialized"

        self.tracked_indices = []
        self.current_kwargs = {k: None for k in self.kwargs.keys()}

        return self

    @abc.abstractmethod
    def __next__(self) -> torch.Tensor:
        assert self.iter is not None, "Uninitialized"

        try:
            indices = next(self.iter)
        except StopIteration:
            self.iter = None
            self.kwargs = None
            raise StopIteration()

        self.tracked_indices.append(indices)
        if not self.static_kwargs:
            self.current_kwargs = {
                k: t[indices] for k, t in self.kwargs.items()
            }
        else:
            self.current_kwargs = {k: t for k, t in self.kwargs.items()}

        return indices

    @abc.abstractmethod
    def __len__(self) -> int:
        pass

    @abc.abstractmethod
    def __copy__(self):
        pass

from typing import Iterable, Sequence, Sized
import abc

import torch

from utils.sample.ISampler import ISampler


class ILoader(abc.ABC, Iterable[torch.Tensor], Sized):

    def __init__(
        self,
        sampler: ISampler,
        clone: bool = False,
    ):
        self.sampler = sampler
        self.clone = clone

        self.tensors = None
        self.device = None

        self.iter = None

    def initialize(
        self,
        tensors: dict[str, torch.Tensor],
        **kwargs: torch.Tensor,
    ) -> None:
        assert self.iter is None, "Already initialized"

        self.tensors = tensors

        template_tensor = None
        for tensor in self.tensors.values():
            if tensors is None:
                continue
            template_tensor = tensor
            break
        assert template_tensor is not None, "No tensors provided"

        self.device = template_tensor.device
        self._initialize_sampler(
            tensor=template_tensor,
            **kwargs,
        )

    def _initialize_sampler(
        self,
        tensor: torch.Tensor,
        **kwargs,
    ):
        self.sampler.initialize(tensor=tensor, **kwargs)

    def __iter__(self) -> Iterable:
        self.iter = iter(self.sampler)
        return self

    def __next__(self) -> dict[str, torch.Tensor]:
        assert self.iter is not None, "Uninitialized"

        try:
            indices = next(self.iter)
        except StopIteration:
            self.iter = None
            self.tensors = None
            self.device = None
            raise StopIteration()

        items = self._next_items(indices)
        if self.clone:
            items = {k: v.clone() for k, v in items.items()}

        return items

    @abc.abstractmethod
    def _next_items(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        pass

    @abc.abstractmethod
    def reconstruct(
        self, **kwargs: Sequence[torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        pass

    @abc.abstractmethod
    def __copy__(self):
        pass

    def __len__(self) -> int:
        return len(self.sampler)

    @property
    def current_kwargs(self):
        return self.sampler.current_kwargs

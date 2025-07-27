from __future__ import annotations
from typing import Iterable, Sequence
import copy

import torch

from .ILoader import ILoader


class GpuPrefetcher(ILoader):

    def __init__(self, loader: ILoader, gpu: int = 0):
        self.loader = loader
        self.gpu = gpu

        self.iter = None
        self.loader_len = None

        self.loaded_items = None
        self.loaded_kwargs = None
        self.next_items = None
        self.next_kwargs = None

    def initialize(
        self,
        tensors: dict[str, torch.Tensor],
        **kwargs,
    ) -> None:
        assert self.iter is None, "Already initialized"

        self.loaded_items = None
        self.loaded_kwargs = None
        self.next_items = None
        self.next_kwargs = None

        self.loader.initialize(tensors=tensors, **kwargs)
        self.loader_len = len(self.loader)

    def _preload(self) -> None:
        assert self.iter is not None, "Uninitialized"

        try:
            self.next_items = next(self.iter)
            self.next_kwargs = self.loader.current_kwargs
        except StopIteration:
            self.next_items = None
            self.next_kwargs = None
            return

        self.next_items = {
            k: (t if t is None else t.to(self.gpu, non_blocking=True))
            for k, t in self.next_items.items()
        }

    def __iter__(self) -> Iterable:
        self.loaded_items = None
        self.loaded_kwargs = None
        self.next_items = None
        self.next_kwargs = None

        self.iter = iter(self.loader)
        self._preload()
        return self

    def __next__(self) -> torch.Tensor:
        self.loaded_items = self.next_items
        self.loaded_kwargs = self.next_kwargs

        if self.loaded_items is None:
            self.iter = None
            self.loader_len = None
            raise StopIteration()

        self._preload()

        return self.loaded_items

    def _next_items(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        raise NotImplementedError(
            "GpuPrefetcher does not support _next_items method"
        )

    def __len__(self) -> int:
        return self.loader_len

    def reconstruct(self, **kwargs) -> dict[str, torch.Tensor]:
        return self.loader.reconstruct(**kwargs)

    def __copy__(self):
        return GpuPrefetcher(loader=copy.copy(self.loader), gpu=self.gpu)

    @property
    def current_kwargs(self):
        return self.loaded_kwargs

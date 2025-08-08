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

        self.loaded_kwargs = None
        self.loaded_order = None
        self.loaded_waterbody_type = None
        self.next_items = None
        self.next_kwargs = None
        self.next_order = None
        self.next_waterbody_type = None

    def initialize(
        self,
        tensors: dict[str, torch.Tensor],
        **kwargs,
    ) -> None:
        assert self.iter is None, "Already initialized"

        self.loaded_kwargs = None
        self.loaded_order = None
        self.loaded_waterbody_type = None
        self.next_items = None
        self.next_kwargs = None
        self.next_order = None
        self.next_waterbody_type = None

        self.loader.initialize(tensors=tensors, **kwargs)
        self.loader_len = len(self.loader)

    def _preload(self) -> None:
        assert self.iter is not None, "Uninitialized"

        try:
            self.next_items = next(self.iter)
            self.next_kwargs = self.loader.current_kwargs
            try:
                self.next_order = self.loader.current_order
            except AttributeError:
                pass
            try:
                self.next_waterbody_type = self.loader.current_waterbody_type
            except AttributeError:
                pass
        except StopIteration:
            self.next_items = None
            self.next_kwargs = None
            self.next_order = None
            self.next_waterbody_type = None
            return

        self.next_items = {
            k: (t if t is None else t.to(self.gpu, non_blocking=True))
            for k, t in self.next_items.items()
        }

    def __iter__(self) -> Iterable:
        self.loaded_kwargs = None
        self.loaded_order = None
        self.loaded_waterbody_type = None
        self.next_items = None
        self.next_kwargs = None
        self.next_order = None
        self.next_waterbody_type = None

        self.iter = iter(self.loader)
        self._preload()
        return self

    def __next__(self) -> torch.Tensor:
        loaded_items = self.next_items
        self.loaded_kwargs = self.next_kwargs
        self.loaded_order = self.next_order
        self.loaded_waterbody_type = self.next_waterbody_type
        self.next_items = None
        self.next_kwargs = None
        self.next_order = None
        self.next_waterbody_type = None

        if loaded_items is None:
            self.iter = None
            self.loader_len = None
            raise StopIteration()

        self._preload()

        return loaded_items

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

    @property
    def current_order(self):
        return self.loaded_order

    @property
    def current_waterbody_type(self):
        return self.loaded_waterbody_type

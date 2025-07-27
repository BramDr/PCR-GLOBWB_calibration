from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from typing import Iterable, Sized
import copy

import torch


class ThreadPrefetcher(Iterable[torch.Tensor], Sized):

    def __init__(self, loader: Iterable[torch.Tensor]):
        self.loader = loader

        self.executor = ThreadPoolExecutor(max_workers=1)

        self.iter = None
        self.future = None

    def __del__(self):
        self.executor.shutdown(wait=True)

    def _preload(self) -> None:
        try:
            next_item = next(self.iter)
        except StopIteration:
            next_item = None
        return next_item

    def __iter__(self) -> Iterable:
        self.iter = iter(self.loader)
        self.future = self.executor.submit(self._preload)
        return self

    def __next__(self) -> torch.Tensor:
        item = self.future.result()

        if item is None:
            self.iter = None
            self.future = None
            raise StopIteration()

        self.future = self.executor.submit(self._preload)

        return item

    def __len__(self) -> int:
        return len(self.loader)

    def __copy__(self):
        return ThreadPrefetcher(loader=copy.copy(self.loader))

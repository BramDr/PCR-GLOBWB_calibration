import abc
from typing import Protocol, Sequence

import torch
import numpy as np

from utils.run.IRunner import IRunner


class Hook(Protocol):
    def __call__(loss: torch.Tensor) -> None: ...


class ITrainer(abc.ABC):

    def __init__(self) -> None:
        self.hooks: Sequence[Hook] = []

    def register_hook(self, hook: Hook) -> None:
        self.hooks.append(hook)

    def deregister_hook(self, hook: Hook) -> None:
        self.hooks.remove(hook)

    def set_optimize(self, optimize: bool) -> None:
        self.optimize = optimize

    def on_train(self, loss: torch.Tensor) -> None:
        for hook in self.hooks:
            hook(loss=loss)

    @abc.abstractmethod
    def initialize(
        self,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs,
    ) -> None:
        pass

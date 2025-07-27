import abc
from typing import Protocol

import torch
import numpy as np


class Hook(Protocol):
    def __call__(**kwargs: torch.Tensor | None) -> None: ...


class IRunner(abc.ABC):

    def __init__(self) -> None:
        self.forward_hooks: list[Hook] = []
        self.forward_features: list[str] = []
        self.run_hooks: list[Hook] = []
        self.run_features: list[str] = []

    def register_forward_features(self, features: list[str], **kwargs) -> None:
        assert len(features) > 0, "No features to register for forward."
        # print(self.__class__.__name__, "register_forward_features", features)
        self.forward_features += features
        self.forward_features = list(set(self.forward_features))

    def register_forward_hook(self, hook: Hook) -> None:
        self.forward_hooks.append(hook)

    def deregister_forward_hook(self, hook: Hook) -> None:
        self.forward_hooks.remove(hook)

    def register_run_features(self, features: list[str], **kwargs) -> None:
        assert len(features) > 0, "No features to register for run."
        # print(self.__class__.__name__, "register_run_features", features)
        self.run_features += features
        self.run_features = list(set(self.run_features))

    def register_run_hook(self, hook: Hook) -> None:
        self.run_hooks.append(hook)

    def deregister_run_hook(self, hook: Hook) -> None:
        self.run_hooks.remove(hook)

    def on_forward(self, **kwargs: torch.Tensor | None) -> None:
        for hook in self.forward_hooks:
            hook(**kwargs)

    def on_run(self, **kwargs: torch.Tensor | None) -> None:
        # print(self.__class__.__name__, "on_run", kwargs.keys())
        for hook in self.run_hooks:
            hook(**kwargs)

    @abc.abstractmethod
    def run(
        self,
        samples: torch.Tensor | None = None,
        waterbody_types: torch.Tensor | None = None,
        verbose: int = 0,
        **kwargs: torch.Tensor | None
    ) -> None:
        pass

    @abc.abstractmethod
    def transform(
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def detransform(
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def x_index(self, feature: str) -> int:
        pass

    @abc.abstractmethod
    def y_index(self, feature: str) -> int:
        pass

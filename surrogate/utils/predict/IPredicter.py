import abc
from typing import Protocol

import torch
import numpy as np


class Hook(Protocol):
    def __call__(**kwargs: torch.Tensor | None): ...


class IPredicter(abc.ABC):

    def __init__(self):
        self.predict_hooks: list[Hook] = []
        self.predict_features: list[str] = []

    def register_predict_features(self, features: list[str]):
        assert len(features) > 0, "No features to register for prediction."
        # print(self.__class__.__name__, "register_predict_features", features)
        self.predict_features += features
        self.predict_features = list(set(self.predict_features))

    def register_predict_hook(self, hook: Hook):
        self.predict_hooks.append(hook)

    def deregister_predict_hook(self, hook: Hook):
        self.predict_hooks.remove(hook)

    def on_predict(self, **kwargs: torch.Tensor | None):
        for hook in self.predict_hooks:
            hook(**kwargs)

    @abc.abstractmethod
    def run(self, verbose: int = 0, **kwargs: torch.Tensor | None):
        pass

    @abc.abstractmethod
    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        pass

    @abc.abstractmethod
    def detransform(
        self,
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

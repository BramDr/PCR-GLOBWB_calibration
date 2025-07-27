import abc
import copy
from typing import Protocol

import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.load.ILoader import ILoader


class Hook(Protocol):
    def __call__() -> None: ...


class ISuperRunner(IRunner, abc.ABC):

    def __init__(self, runner: IRunner, loader: ILoader) -> None:
        super().__init__()

        self.initialize_hooks: list[Hook] = []

        self.runner = runner
        self.loader = loader

        self.runner.register_forward_hook(self.on_runner_forward)
        self.runner.register_run_hook(self.on_runner_run)

        self.loader_count = None

        self.forward_samples = None
        self.forward_count = None
        self.run_samples = None
        self.run_count = None

    def register_initialize_hook(self, hook: Hook) -> None:
        self.initialize_hooks.append(hook)

    def deregister_initialize_hook(self, hook: Hook) -> None:
        self.initialize_hooks.remove(hook)

    def initialize(self) -> None:
        self.loader_count = len(self.loader)
        self.forward_samples = {}
        self.forward_count = 0
        for feature in self.forward_features:
            self.forward_samples[feature] = []
        self.run_samples = {}
        self.run_count = 0
        for feature in self.run_features:
            self.run_samples[feature] = []
        self.on_initialize()

    def on_initialize(self) -> None:
        for hook in self.initialize_hooks:
            hook()

    def register_forward_features(self, features: list[str]) -> None:
        super().register_forward_features(features=features)
        self.runner.register_forward_features(features=features)

    def on_runner_forward(self, **kwargs: torch.Tensor | None) -> None:
        if len(self.forward_features) == 0:
            return

        assert self.forward_count < self.loader_count

        for feature in self.forward_features:
            value = kwargs[feature]
            self.forward_samples[feature].append(value)

        self.forward_count += 1
        if self.forward_count == self.loader_count:
            self.on_forward()

    def on_forward(self) -> None:
        forwards = self.reconstruct(**self.forward_samples)
        super().on_forward(**forwards)

    def register_run_features(self, features: list[str]) -> None:
        super().register_run_features(features=features)
        self.runner.register_run_features(features=features)

    def on_runner_run(self, **kwargs: torch.Tensor | None) -> None:
        if len(self.run_features) == 0:
            return

        assert self.run_count < self.loader_count

        for feature in self.run_features:
            value = kwargs[feature]
            self.run_samples[feature].append(value)

        self.run_count += 1
        if self.run_count == self.loader_count:
            self.on_run()

    def on_run(self) -> None:
        # print(self.__class__.__name__, "on_run", self.run_samples.keys())
        runs = self.reconstruct(**self.run_samples)
        super().on_run(**runs)

    def reconstruct(
        self, **kwargs: list[torch.Tensor | None]
    ) -> dict[str, torch.Tensor | None]:
        assert (
            len(kwargs) > 0
        ), "Reconstruction requires at least one variable."
        return self.loader.reconstruct(**kwargs)

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.runner.transform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
            **kwargs,
        )

    def detransform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return self.runner.detransform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
            **kwargs,
        )

    def x_index(self, feature: str) -> int:
        return self.runner.x_index(feature=feature)

    def y_index(self, feature: str) -> int:
        return self.runner.y_index(feature=feature)

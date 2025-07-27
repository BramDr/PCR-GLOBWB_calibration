import abc
import functools as ft
from typing import Protocol

import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.run.ReplacementModule import ReplacementModule


class Hook(Protocol):
    def __call__() -> None: ...


class ICombinedRunner(IRunner, abc.ABC):

    def __init__(
        self,
        runners: dict[str, IRunner],
    ) -> None:
        super().__init__()

        self.runners = runners

        self.initialize_hooks: list[Hook] = []
        self.replacement_module = ReplacementModule(
            transform_fn=self.transform, detransform_fn=self.detransform
        )

        for prefix, runner in self.runners.items():
            on_prefix_runner_run = ft.partial(
                self.on_runner_run, prefix=prefix
            )
            runner.register_run_hook(on_prefix_runner_run)

        self.ys = None
        self.loader_kwargs = None

    def register_initialize_hook(self, hook: Hook) -> None:
        self.initialize_hooks.append(hook)

    def deregister_initialize_hook(self, hook: Hook) -> None:
        self.initialize_hooks.remove(hook)

    def initialize(self) -> None:
        self.ys = {}
        self.loader_kwargs = None
        self.on_initialize()

    def on_initialize(self) -> None:
        for hook in self.initialize_hooks:
            hook()

    def register_forward_features(
        self, features: list[str], **kwargs: torch.Tensor
    ) -> None:
        subfeatures = [
            f for f in features if not f.startswith(tuple(self.runners.keys()))
        ]
        assert len(subfeatures) == 0, (
            f"ICombinedRunner.register_forward_features called with features {subfeatures}, "
            f"but only {self.runners.keys()} features are allowed."
        )

        super().register_forward_features(features=features)

        for prefix, runner in self.runners.items():
            subfeatures = [
                f.removeprefix(prefix)
                for f in features
                if f.startswith(prefix)
            ]
            if len(subfeatures) > 0:
                runner.register_forward_features(features=subfeatures)

    def register_run_features(
        self, features: list[str], **kwargs: torch.Tensor
    ) -> None:
        subfeatures = [
            f for f in features if not f.startswith(tuple(self.runners.keys()))
        ]
        assert len(subfeatures) == 0, (
            f"ICombinedRunner.register_run_features called with features {subfeatures}, "
            f"but only {self.runners.keys()} features are allowed."
        )

        super().register_run_features(features=features)

        for prefix, runner in self.runners.items():
            subfeatures = [
                f.removeprefix(prefix)
                for f in features
                if f.startswith(prefix)
            ]
            if len(subfeatures) > 0:
                runner.register_run_features(features=subfeatures)

    def on_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ) -> None:
        if len(self.run_features) == 0:
            return

        subfeatures = [
            f.removeprefix(prefix)
            for f in self.run_features
            if f.startswith(prefix)
        ]
        self.ys[prefix] = {f: kwargs[f] for f in subfeatures}

        if len(self.ys) == len(self.runners):
            self.on_run()

    def on_run(self) -> None:
        runs = {f"{p}{n}": t for p, d in self.ys.items() for n, t in d.items()}
        super().on_run(**runs)

    def before_run(
        self,
        loader_kwargs: dict[str, torch.Tensor],
        **kwargs: torch.Tensor,
    ) -> None:
        self.loader_kwargs = loader_kwargs
        return kwargs

    def before_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ) -> None:
        return kwargs

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor | None,
    ) -> None:

        # Initialize
        self.initialize()

        kwargs = self.before_run(
            **kwargs,
            loader_kwargs=loader_kwargs,
        )

        # Run
        for prefix, runner in self.runners.items():
            if verbose > 0:
                print(f"running {prefix} model")

            runner_kwargs = {
                k.removeprefix(prefix): v
                for k, v in kwargs.items()
                if k.startswith(prefix)
            }

            runner_kwargs = self.before_runner_run(
                prefix=prefix,
                **runner_kwargs,
            )

            runner.run(
                **runner_kwargs,
                loader_kwargs=loader_kwargs,
                **kwargs,
                verbose=verbose - 1,
            )

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if not feature.startswith(tuple(self.runners.keys())):
            raise ValueError(
                f"Feature {feature} does not start with any of the runner prefixes: {self.runners.keys()}"
            )
        prefix = next(p for p in self.runners.keys() if feature.startswith(p))
        runner = self.runners[prefix]
        feature = feature.removeprefix(prefix)
        return runner.transform(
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
        if not feature.startswith(tuple(self.runners.keys())):
            raise ValueError(
                f"Feature {feature} does not start with any of the runner prefixes: {self.runners.keys()}"
            )
        prefix = next(p for p in self.runners.keys() if feature.startswith(p))
        runner = self.runners[prefix]
        feature = feature.removeprefix(prefix)
        return runner.detransform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
            **kwargs,
        )

    def x_index(self, feature: str) -> int:
        if not feature.startswith(tuple(self.runners.keys())):
            raise ValueError(
                f"Feature {feature} does not start with any of the runner prefixes: {self.runners.keys()}"
            )
        prefix = next(p for p in self.runners.keys() if feature.startswith(p))
        runner = self.runners[prefix]
        feature = feature.removeprefix(prefix)
        return runner.x_index(feature=feature)

    def y_index(self, feature: str) -> int:
        if not feature.startswith(tuple(self.runners.keys())):
            raise ValueError(
                f"Feature {feature} does not start with any of the runner prefixes: {self.runners.keys()}"
            )
        prefix = next(p for p in self.runners.keys() if feature.startswith(p))
        runner = self.runners[prefix]
        feature = feature.removeprefix(prefix)
        return runner.y_index(feature=feature)

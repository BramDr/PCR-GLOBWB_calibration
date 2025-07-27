import abc
import functools as ft

import torch
import numpy as np

from utils.predict.IPredicter import IPredicter
from utils.run.TransferRunner import TransferRunner


class ICombinedPredicter(IPredicter, abc.ABC):

    def __init__(
        self,
        runner: TransferRunner,
        predicters: dict[str, IPredicter],
    ) -> None:
        super().__init__()

        self.runner = runner
        self.predicters = predicters

        assert (
            len(self.predicters) > 0
        ), "No predicters provided for TransferSuperPredicter."

        for prefix, predicter in self.predicters.items():
            on_prefix_predicter_predict = ft.partial(
                self.on_predicter_predict, prefix=prefix
            )
            predicter.register_predict_hook(on_prefix_predicter_predict)
        self.runner.register_initialize_hook(self.initialize)

        self.predict_samples = None

    def register_predict_features(
        self, features: list[str], **kwargs: torch.Tensor
    ) -> None:
        subfeatures = [
            f
            for f in features
            if not f.startswith(tuple(self.predicters.keys()))
        ]
        assert len(subfeatures) == 0, (
            f"ICombinedRunner.register_forward_features called with features {subfeatures}, "
            f"but only {self.predicters.keys()} features are allowed."
        )

        super().register_predict_features(features=features)

        for prefix, predicter in self.predicters.items():
            subfeatures = [
                f.removeprefix(prefix)
                for f in features
                if f.startswith(prefix)
            ]
            if len(subfeatures) > 0:
                predicter.register_predict_features(features=subfeatures)

    def initialize(self) -> None:
        self.predict_samples = {}

    def on_predicter_predict(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ) -> None:
        subfeatures = [
            f.removeprefix(prefix)
            for f in self.predict_features
            if f.startswith(prefix)
        ]
        self.predict_samples[prefix] = {f: kwargs[f] for f in subfeatures}

        if len(self.predict_samples) == len(self.predicters):
            self.on_predict()

    def on_predict(self) -> None:
        predicts = {
            f"{p}{n}": t
            for p, d in self.predict_samples.items()
            for n, t in d.items()
        }
        self.predict_samples = None
        super().on_predict(**predicts)

    def run(self, verbose: int = 0, **kwargs: torch.Tensor | None) -> None:
        self.runner.run(verbose=verbose, **kwargs)

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        return self.runner.transform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
        )

    def detransform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        return self.runner.detransform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
        )

    def x_index(self, feature: str) -> int:
        return self.runner.x_index(feature=feature)

    def y_index(self, feature: str) -> int:
        return self.runner.y_index(feature=feature)

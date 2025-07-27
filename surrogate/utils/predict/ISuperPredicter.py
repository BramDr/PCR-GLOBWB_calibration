import torch
import numpy as np

from utils.predict.IPredicter import IPredicter
from utils.run.ISuperRunner import ISuperRunner


class ISuperPredicter(IPredicter):

    def __init__(self, predicter: IPredicter, runner: ISuperRunner) -> None:
        super().__init__()

        self.predicter = predicter
        self.runner = runner

        self.loader = self.runner.loader

        self.predicter.register_predict_hook(self.on_predicter_predict)
        self.runner.register_initialize_hook(self.initialize)

        self.loader_count = None
        self.predict_samples = None
        self.predict_count = None

    def register_predict_features(self, features: list[str]) -> None:
        super().register_predict_features(features=features)
        self.predicter.register_predict_features(features=features)

    def initialize(self) -> None:
        self.loader_count = len(self.loader)
        self.predict_samples = {f: [] for f in self.predict_features}
        self.predict_count = 0

    def on_predicter_predict(self, **kwargs: torch.Tensor) -> None:
        assert self.predict_count < self.loader_count

        for feature in self.predict_features:
            value = kwargs[feature]
            self.predict_samples[feature].append(value)

        self.predict_count += 1
        if self.predict_count == self.loader_count:
            self.on_predict()

    def on_predict(self) -> None:
        predicts = self.reconstruct(**self.predict_samples)
        self.loader_count = None
        self.predict_samples = None
        self.predict_count = None
        super().on_predict(**predicts)

    def reconstruct(
        self, **kwargs: list[torch.Tensor | None]
    ) -> dict[str, torch.Tensor | None]:
        return self.runner.reconstruct(**kwargs)

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor | None
    ) -> None:
        self.runner.run(
            verbose=verbose,
            loader_kwargs=loader_kwargs,
            **kwargs,
        )

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
    ) -> torch.Tensor:
        self.runner.transform(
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
        self.runner.detransform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
        )

    def x_index(self, feature: str) -> int:
        self.runner.x_index(feature=feature)

    def y_index(self, feature: str) -> int:
        self.runner.y_index(feature=feature)

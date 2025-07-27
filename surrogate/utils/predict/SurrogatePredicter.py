import torch
import numpy as np

from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.predict.IPredicter import IPredicter
from utils.run.SurrogateRunner import SurrogateRunner


class SurrogatePredicter(IPredicter):

    def __init__(
        self,
        predicters: dict[SURROGATE_TYPES, IPredicter],
        runner: SurrogateRunner,
    ) -> None:
        super().__init__()

        self.predicters = predicters
        self.runner = runner

        predicter = self.predicters[SURROGATE_TYPES.LANDSURFACE]
        predicter.register_predict_hook(self.on_landsurface_predict)
        predicter = self.predicters[SURROGATE_TYPES.ROUTING]
        predicter.register_predict_hook(self.on_routing_predict)
        self.runner.register_initialize_hook(self.initialize)

        self.landsurface_ys = None
        self.routing_ys = None

    def register_predict_features(self, features: list[str]) -> None:
        subfeatures = [
            f
            for f in features
            if not f.startswith("landsurface_")
            and not f.startswith("routing_")
        ]
        assert len(subfeatures) == 0, (
            f"SurrogateRunner.register_predict_features called with features {subfeatures}, "
            "but only landsurface and routing features are allowed."
        )

        super().register_predict_features(features=features)

        subfeatures = [
            f.removeprefix("landsurface_")
            for f in features
            if f.startswith("landsurface_")
        ]
        if len(subfeatures) > 0:
            predicter = self.predicters[SURROGATE_TYPES.LANDSURFACE]
            predicter.register_predict_features(features=subfeatures)

        subfeatures = [
            f.removeprefix("routing_")
            for f in features
            if f.startswith("routing_")
        ]
        if len(subfeatures) > 0:
            predicter = self.predicters[SURROGATE_TYPES.ROUTING]
            predicter.register_predict_features(features=subfeatures)

    def initialize(self) -> None:
        self.landsurface_ys = None
        self.routing_ys = None

    def on_landsurface_predict(self, **kwargs: torch.Tensor | None) -> None:
        self.landsurface_ys = kwargs
        if self.routing_ys is not None:
            self.on_predict()

    def on_routing_predict(self, **kwargs: torch.Tensor | None) -> None:
        self.routing_ys = kwargs
        if self.landsurface_ys is not None:
            self.on_predict()

    def on_predict(self) -> None:
        predicts = {
            f"landsurface_{k}": v for k, v in self.landsurface_ys.items()
        }
        predicts.update(
            {f"routing_{k}": v for k, v in self.routing_ys.items()}
        )
        super().on_predict(**predicts)

    def run(self, verbose: int = 0, **kwargs: torch.Tensor | None) -> None:
        self.runner.run(verbose=verbose, **kwargs)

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

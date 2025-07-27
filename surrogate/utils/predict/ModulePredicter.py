import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.predict.IPredicter import IPredicter


class ModulePredicter(IPredicter):

    def __init__(self, runner: IRunner) -> None:
        super().__init__()

        self.runner = runner

        self.indices = {}

    def register_predict_features(self, features: list[str]) -> None:
        super().register_predict_features(features=features)
        self.runner.register_run_features(features=features)
        self.runner.register_run_hook(self.predict)

        self.indices = {}
        for feature in self.predict_features:
            if feature == "hidden" or feature == "cell" or feature == "y":
                continue
            index = np.nonzero(self.y_features() == feature)[0][0]
            self.indices[feature] = index

    def predict(
        self,
        y: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        **kwargs: torch.Tensor | None
    ) -> None:

        ys = {f: y[..., [i]].cpu() for f, i in self.indices.items()}
        if "hidden" in self.predict_features:
            ys["hidden"] = None if hidden is None else hidden.cpu()
        if "cell" in self.predict_features:
            ys["cell"] = None if cell is None else cell.cpu()
        if "y" in self.predict_features:
            ys["y"] = y.cpu()

        self.on_predict(**ys)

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

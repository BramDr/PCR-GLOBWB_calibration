import torch
import numpy as np

from nn.IModel import IModel

from utils.run.IRunner import IRunner


class ModuleRunner(IRunner):

    def __init__(self, model: IModel) -> None:
        super().__init__()

        self.model = model

        self.forward_indices = {}
        self.run_indices = {}

    def register_forward_features(self, features: list[str]) -> None:
        super().register_forward_features(features=features)

        self.forward_indices = {}
        for feature in self.forward_features:
            if feature == "hidden" or feature == "cell" or feature == "x":
                continue
            index = self.x_index(feature)
            index = torch.tensor([index])
            index = index.to(self.model.device)
            self.forward_indices[feature] = index

    def register_run_features(self, features: list[str]) -> None:
        super().register_run_features(features=features)

        self.run_indices = {}
        for feature in self.run_features:
            if feature == "hidden" or feature == "cell" or feature == "y":
                continue
            index = self.y_index(feature)
            index = torch.tensor([index])
            index = index.to(self.model.device)
            self.run_indices[feature] = index

    def run(
        self,
        x: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        verbose: int = 0,
        **kwargs,
    ) -> None:

        # Run
        if verbose > 0:
            print("running model")

        xs = {f: x[..., i].clone() for f, i in self.forward_indices.items()}
        if "hidden" in self.forward_features:
            xs["hidden"] = hidden
        if "cell" in self.forward_features:
            xs["cell"] = cell
        if "x" in self.forward_features:
            xs["x"] = x
        if len(xs) > 0:
            self.on_forward(**xs)

        if hidden is not None and cell is not None:
            y = self.model(x, hidden=hidden, cell=cell)
        else:
            y = self.model(x)

        if isinstance(y, tuple):
            hidden = y[1][0].detach()
            cell = y[1][1].detach()
            y = y[0]

        ys = {f: y[..., i].clone() for f, i in self.run_indices.items()}
        if "hidden" in self.run_features:
            ys["hidden"] = hidden
        if "cell" in self.run_features:
            ys["cell"] = cell
        if "y" in self.run_features:
            ys["y"] = y
        if len(ys) > 0:
            self.on_run(**ys)

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        **kwargs: torch.Tensor,
    ) -> torch.Tensor:
        assert dataset in [
            "input",
            "output",
        ], f"dataset {dataset} not recognized"

        if dataset == "input":
            transformer = self.model.input_transformers[feature]
        elif dataset == "output":
            transformer = self.model.output_transformers[feature]

        tensor = transformer.transform(tensor)
        return tensor

    def detransform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        **kwargs: torch.Tensor,
    ) -> torch.Tensor:
        assert dataset in [
            "input",
            "output",
        ], f"dataset {dataset} not recognized"

        if dataset == "input":
            transformer = self.model.input_transformers[feature]
        elif dataset == "output":
            transformer = self.model.output_transformers[feature]

        tensor = transformer.detransform(tensor)
        return tensor

    def x_index(self, feature: str) -> int:
        index = np.nonzero(self.model.input_features == feature)[0]
        if len(index) == 0:
            raise ValueError(f"Feature {feature} not found in input features.")
        if len(index) > 1:
            raise ValueError(
                f"Feature {feature} found multiple times in input features."
            )
        return index[0]

    def y_index(self, feature: str) -> int:
        index = np.nonzero(self.model.output_features == feature)[0]
        if len(index) == 0:
            raise ValueError(
                f"Feature {feature} not found in output features."
            )
        if len(index) > 1:
            raise ValueError(
                f"Feature {feature} found multiple times in output features."
            )
        return index[0]

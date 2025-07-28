import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.run.ModuleRunner import ModuleRunner


class DerivedRunner(IRunner):

    def __init__(
        self,
        runner: ModuleRunner,
        input_influx_features: list[str],
        input_outflux_features: list[str],
        storage_feature: str,
        output_influx_features: list[str],
        output_outflux_features: list[str],
        derive_feature: str,
    ) -> None:
        super().__init__()

        self.runner = runner
        self.input_influx_features = input_influx_features
        self.input_outflux_features = input_outflux_features
        self.storage_feature = storage_feature
        self.output_influx_features = output_influx_features
        self.output_outflux_features = output_outflux_features
        self.derive_feature = derive_feature

        self.final_storage_feature = f"final_{self.storage_feature}"

        self.runner.register_run_hook(self.on_runner_run)
        self.runner.register_run_features(
            features=[self.storage_feature]
            + self.output_influx_features
            + self.output_outflux_features
        )

        self.input_influx_indices = []
        for feature in self.input_influx_features:
            index = self.x_index(feature)
            self.input_influx_indices.append(index)
        self.input_outflux_indices = []
        for feature in self.input_outflux_features:
            index = self.x_index(feature)
            self.input_outflux_indices.append(index)
        index = self.y_index(self.storage_feature)
        self.storage_index = index
        index = self.y_index(self.derive_feature)
        self.derived_index = index

        self.input_influx = None
        self.input_outflux = None
        self.final_storage = None

    def initialize(self) -> None:
        self.input_influx = 0
        self.input_outflux = 0
        self.final_storage = None

    def register_forward_features(self, features: list[str]) -> None:
        super().register_forward_features(features=features)
        self.runner.register_forward_features(features=features)

    def register_run_features(self, features: list[str]) -> None:
        super().register_run_features(features=features)
        self.runner.register_run_features(features=features)

    def prepare_derive(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        self.input_influx = 0
        self.input_outflux = 0

        for feature, index in zip(
            self.input_influx_features, self.input_influx_indices
        ):
            tensor = x[..., [index]]
            tensor = self.detransform(
                feature=feature,
                dataset="input",
                tensor=tensor,
            )
            self.input_influx += tensor

        for feature, index in zip(
            self.input_outflux_features, self.input_outflux_indices
        ):
            tensor = x[..., [index]]
            tensor = self.detransform(
                feature=feature,
                dataset="input",
                tensor=tensor,
            )
            self.input_outflux += tensor

        self.final_storage = kwargs.pop(self.final_storage_feature, None)
        if self.final_storage is not None:
            self.final_storage = self.detransform(
                feature=self.storage_feature,
                dataset="output",
                tensor=self.final_storage,
            )

        return kwargs

    def on_runner_run(self, **kwargs: torch.Tensor | None) -> None:
        if len(self.run_features) == 0:
            return

        derive = (
            "y" in self.run_features
            or self.derive_feature in self.run_features
        )
        if not derive:
            self.on_run(**kwargs)
            return

        derived = self.execute_derive(**kwargs)

        kwargs = {f: kwargs[f] for f in self.run_features}
        if "y" in kwargs:
            kwargs["y"][..., [self.derived_index]] = derived
        if self.derive_feature in kwargs:
            kwargs[self.derive_feature] = derived

        self.on_run(**kwargs)

    def execute_derive(self, **kwargs: torch.Tensor | None) -> None:
        self.output_influx = 0
        self.output_outflux = 0

        for feature in self.output_influx_features:
            tensor = kwargs[feature]
            tensor = self.detransform(
                feature=feature,
                dataset="output",
                tensor=tensor,
            )
            self.output_influx += tensor

        for feature in self.output_outflux_features:
            tensor = kwargs[feature]
            tensor = self.detransform(
                feature=feature,
                dataset="output",
                tensor=tensor,
            )
            self.output_outflux += tensor

        derived = (
            self.input_influx
            + self.output_influx
            - self.input_outflux
            - self.output_outflux
        )

        storage = kwargs[self.storage_feature]
        storage = self.detransform(
            feature=self.storage_feature,
            dataset="output",
            tensor=storage,
        )

        difference = torch.diff(storage, dim=0, prepend=self.final_storage)
        start = derived.shape[0] - difference.shape[0]
        derived[start:, ...] -= difference
        derived = self.transform(
            feature=self.derive_feature,
            dataset="output",
            tensor=derived,
        )

        return derived

    def run(
        self,
        x: torch.Tensor,
        verbose: int = 0,
        **kwargs,
    ) -> None:

        self.initialize()

        kwargs = self.prepare_derive(x=x, **kwargs)

        self.runner.run(
            x=x,
            verbose=verbose - 1,
            **kwargs,
        )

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

    def x_index(self, feature: str) -> np.ndarray:
        return self.runner.x_index(feature=feature)

    def y_index(self, feature: str) -> np.ndarray:
        return self.runner.y_index(feature=feature)

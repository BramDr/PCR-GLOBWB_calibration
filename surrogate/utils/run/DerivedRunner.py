import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.run.ModuleRunner import ModuleRunner

from nn.IModel import IModel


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

        self.area_feature = "routing_area_sum_agg"
        self.area_index = self.x_index(self.area_feature)

        self.influx = None
        self.outflux = None
        self.final_storage = None
        self.area = None

    def initialize(self) -> None:
        self.influx = None
        self.outflux = None
        self.final_storage = None
        self.area = None

    def register_forward_features(self, features: list[str]) -> None:
        super().register_forward_features(features=features)
        self.runner.register_forward_features(features=features)

    def register_run_features(self, features: list[str]) -> None:
        super().register_run_features(features=features)
        self.runner.register_run_features(features=features)

    def prepare_derive(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        # tensor = x[..., [self.area_index]]
        # tensor = self.detransform(
        #     feature=self.area_feature,
        #     dataset="input",
        #     tensor=tensor,
        # )
        # self.area = tensor[[0], ...]

        influxes = []
        for feature, index in zip(
            self.input_influx_features, self.input_influx_indices
        ):
            tensor = x[..., [index]]
            tensor = self.detransform(
                feature=feature,
                dataset="input",
                tensor=tensor,
            )
            # if feature.endswith("_mean"):
            #     tensor = tensor * (self.area / 86400)
            influxes.append(tensor[..., 0])
        self.influx = torch.stack(influxes, dim=-1)
        self.influx = self.influx.sum(dim=-1, keepdim=True)

        outfluxes = []
        for feature, index in zip(
            self.input_outflux_features, self.input_outflux_indices
        ):
            tensor = x[..., [index]]
            tensor = self.detransform(
                feature=feature,
                dataset="input",
                tensor=tensor,
            )
            # if feature.endswith("_mean"):
            #     tensor = tensor * (self.area / 86400)
            outfluxes.append(tensor[..., 0])
        self.outflux = torch.stack(outfluxes, dim=-1)
        self.outflux = self.outflux.sum(dim=-1, keepdim=True)

        self.final_storage = kwargs.pop(self.final_storage_feature, None)
        if self.final_storage is not None:
            self.final_storage = self.detransform(
                feature=self.storage_feature,
                dataset="output",
                tensor=self.final_storage,
            )
            # if self.storage_feature.endswith("_mean"):
            #     self.final_storage = self.final_storage * (self.area / 86400)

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

        for feature in self.output_influx_features:
            tensor = kwargs[feature]
            tensor = self.detransform(
                feature=feature,
                dataset="output",
                tensor=tensor,
            )
            # if feature.endswith("_mean"):
            #     tensor = tensor * (self.area / 86400)
            self.influx += tensor

        for feature in self.output_outflux_features:
            tensor = kwargs[feature]
            tensor = self.detransform(
                feature=feature,
                dataset="output",
                tensor=tensor,
            )
            # if feature.endswith("_mean"):
            #     tensor = tensor * (self.area / 86400)
            self.outflux += tensor

        derived = self.influx - self.outflux

        storage = kwargs[self.storage_feature]
        storage = self.detransform(
            feature=self.storage_feature,
            dataset="output",
            tensor=storage,
        )
        # if self.storage_feature.endswith("_mean"):
        #     storage = storage * (self.area / 86400)

        if "anomaly" in self.storage_feature:
            difference = storage
        else:
            difference = torch.diff(storage, dim=0, prepend=self.final_storage)
        start = derived.shape[0] - difference.shape[0]
        derived[start:, ...] -= difference

        derived = self.transform(
            feature=self.derive_feature,
            dataset="output",
            tensor=derived,
        )

        self.influx = None
        self.outflux = None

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
        **kwargs: torch.Tensor,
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
        **kwargs: torch.Tensor,
    ) -> torch.Tensor:
        return self.runner.detransform(
            feature=feature,
            dataset=dataset,
            tensor=tensor,
            **kwargs,
        )

    def x_index(self, feature: str) -> np.ndarray:
        return self.runner.x_index(feature=feature)

    def y_index(self, feature: str) -> np.ndarray:
        return self.runner.y_index(feature=feature)

    @property
    def model(self) -> IModel:
        return self.runner.model

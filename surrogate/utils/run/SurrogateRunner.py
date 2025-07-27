import torch
import numpy as np

from utils.run.IRunner import IRunner
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.run.ICombinedRunner import ICombinedRunner


class SurrogateRunner(ICombinedRunner):

    def __init__(
        self,
        runners: dict[SURROGATE_TYPES, IRunner],
        integrate: bool = False,
        integrate_features: dict[str, dict[str, str]] = {},
    ) -> None:
        runners = {k.value: v for k, v in runners.items()}
        super().__init__(runners=runners)

        self.integrate = integrate
        self.integrate_features = integrate_features

        self.transfer_features = []
        self.integrate_indices = {}

        if self.integrate:

            # Store transfer features
            for key in self.integrate_features.keys():
                ffeatures = self.integrate_features[key].keys()
                self.transfer_features.extend(ffeatures)
            self.transfer_features = list(set(self.transfer_features))

            # Register run
            runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
            runner.register_run_features(features=self.transfer_features)

            # Store integrate indices
            runner = self.runners[SURROGATE_TYPES.ROUTING.value]
            for key in self.integrate_features.keys():
                ffeatures = self.integrate_features[key].keys()
                tfeaturest = self.integrate_features[key].values()

                self.integrate_indices[key] = {}

                for ffeature, (tfeature1, tfeature2) in zip(
                    ffeatures, tfeaturest
                ):
                    tindex1 = runner.x_index(tfeature1)
                    tindex2 = runner.x_index(tfeature2)
                    self.integrate_indices[key][ffeature] = (tindex1, tindex2)

        self.landsurface_area_feature = "routing_area"
        runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
        index = runner.x_index(feature=self.landsurface_area_feature)
        self.landsurface_area_index = index

        self.routing_area_feature = "routing_area_sum_agg"
        runner = self.runners[SURROGATE_TYPES.ROUTING.value]
        index = runner.x_index(feature=self.routing_area_feature)
        self.routing_area_index = index

        self.landsurface_area = None
        self.routing_area = None
        self.integrations = None

    def initialize(self) -> None:
        self.landsurface_area = None
        self.routing_area = None
        self.integrations = {}
        super().initialize()

    def before_run(
        self,
        loader_kwargs: dict[str, torch.Tensor],
        **kwargs: torch.Tensor,
    ) -> None:
        kwargs = super().before_run(loader_kwargs=loader_kwargs, **kwargs)
        if not self.integrate:
            return kwargs

        landsurface_x = kwargs["landsurface_x"]
        routing_x = kwargs["routing_x"]
        self.prepare_integrate(
            landsurface_x=landsurface_x,
            routing_x=routing_x,
        )

        return kwargs

    def prepare_integrate(
        self,
        landsurface_x: torch.Tensor,
        routing_x: torch.Tensor,
    ) -> None:

        # Store detransformed landsurface area
        runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
        area = landsurface_x[0, ..., self.landsurface_area_index]
        area = area[None, ..., None]
        area = runner.detransform(
            tensor=area,
            feature=self.landsurface_area_feature,
            dataset="input",
            **self.loader_kwargs,
        )
        self.landsurface_area = area

        # Store detransformed routing area
        runner = self.runners[SURROGATE_TYPES.ROUTING.value]
        area = routing_x[0, ..., self.routing_area_index]
        area = area[None, ..., None]
        area = runner.detransform(
            tensor=area,
            feature=self.routing_area_feature,
            dataset="input",
            **self.loader_kwargs,
        )
        self.routing_area = area

    def on_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ) -> None:
        super().on_runner_run(
            prefix=prefix,
            **kwargs,
        )
        if not self.integrate:
            return
        if prefix != SURROGATE_TYPES.LANDSURFACE.value:
            return
        self.store_integrate(**kwargs)

    def store_integrate(
        self,
        **kwargs: torch.Tensor,
    ) -> None:
        runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
        for feature in self.transfer_features:
            tensor = kwargs[feature]
            tensor = runner.detransform(
                tensor=tensor,
                feature=feature,
                dataset="output",
                **self.loader_kwargs,
            )
            self.integrations[feature] = tensor

    def before_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ) -> None:
        kwargs = super().before_runner_run(prefix=prefix, **kwargs)
        if not self.integrate:
            return kwargs
        if prefix != SURROGATE_TYPES.ROUTING.value:
            return kwargs
        return self.execute_integrate(**kwargs)

    def execute_integrate(
        self,
        **kwargs,
    ) -> torch.Tensor:

        area = self.routing_area
        runner = self.runners[SURROGATE_TYPES.ROUTING.value]

        for key in self.integrate_indices.keys():
            ffeatures = self.integrate_indices[key].keys()
            tfeaturest = self.integrate_features[key].values()
            tindicest = self.integrate_indices[key].values()

            ftensors = []
            tindices = []
            for ffeature, (tfeature1, tfeature2), (tindex1, tindex2) in zip(
                ffeatures, tfeaturest, tindicest
            ):
                ftensor = self.integrations[ffeature]

                ftensor1 = ftensor
                if tfeature1.endswith("_flux"):
                    ftensor1 = ftensor1 * (area / 86400)  # Mean to flux
                ftensor1 = runner.transform(
                    tensor=ftensor1,
                    feature=tfeature1,
                    dataset="input",
                    **self.loader_kwargs,
                )
                ftensors.append(ftensor1)
                tindices.append(tindex1)

                ftensor2 = ftensor
                if tfeature2.endswith("_flux"):
                    ftensor2 = ftensor2 * (area / 86400)  # Mean to flux
                ftensor2 = runner.transform(
                    tensor=ftensor2,
                    feature=tfeature2,
                    dataset="input",
                    **self.loader_kwargs,
                )
                ftensors.append(ftensor2)
                tindices.append(tindex2)

            ftensor = torch.concat(ftensors, dim=-1)

            ttensor = kwargs[key]
            ttensor[..., tindices] = ftensor
            kwargs[key] = ttensor

        return kwargs

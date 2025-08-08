import torch
from typing import Literal

from utils.run.IRunner import IRunner
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.run.ICombinedRunner import ICombinedRunner


class SurrogateRunner(ICombinedRunner):

    def _swap_flux_mean_features(
        self, features: dict[str, dict[str, tuple[str, str]]]
    ) -> dict[str, dict[str, tuple[str, str]]]:
        for key in features.keys():
            ffeatures = features[key].keys()
            tfeaturest = features[key].values()
            for ffeature, (
                tfeature_flux,
                tfeature_mean,
            ) in zip(ffeatures, tfeaturest):

                if tfeature_flux.endswith("_flux") and tfeature_mean.endswith(
                    "_mean"
                ):
                    pass
                elif tfeature_flux.endswith(
                    "_mean"
                ) and tfeature_mean.endswith("_flux"):
                    tfeature_flux, tfeature_mean = (
                        tfeature_mean,
                        tfeature_flux,
                    )
                else:
                    raise ValueError(
                        f"Features {tfeature_flux} and {tfeature_mean} do not end with '_flux' and '_mean' respectively."
                    )
                features[key][ffeature] = (
                    tfeature_flux,
                    tfeature_mean,
                )
        return features

    def __init__(
        self,
        runners: dict[SURROGATE_TYPES, IRunner],
        integrate: bool = False,
        waterbody_action: Literal["NONE", "IGNORE", "AGGREGATE"] = "NONE",
        integrate_features: dict[str, dict[str, tuple]] = {},
    ) -> None:
        runners = {k.value: v for k, v in runners.items()}
        super().__init__(runners=runners)

        self.integrate = integrate
        self.waterbody_action = waterbody_action
        self.integrate_features = integrate_features

        self.integrate_features_set = []
        self.integrate_indices = {}

        if self.integrate:
            # Swap to features so they order flux and then mean
            self.integrate_features = self._swap_flux_mean_features(
                features=self.integrate_features
            )

            # Store transfer features
            for key in self.integrate_features.keys():
                ffeatures = self.integrate_features[key].keys()
                self.integrate_features_set.extend(ffeatures)
            self.integrate_features_set = list(
                set(self.integrate_features_set)
            )

            # Register run
            runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
            runner.register_run_features(features=self.integrate_features_set)

            # Store integrate indices
            runner = self.runners[SURROGATE_TYPES.ROUTING.value]
            for key in self.integrate_features.keys():
                ffeatures = self.integrate_features[key].keys()
                tfeaturest = self.integrate_features[key].values()

                self.integrate_indices[key] = {}

                for ffeature, (tfeature_flux, tfeature_mean) in zip(
                    ffeatures, tfeaturest
                ):
                    tindex_flux = runner.x_index(tfeature_flux)
                    tindex_mean = runner.x_index(tfeature_mean)
                    self.integrate_indices[key][ffeature] = (
                        tindex_flux,
                        tindex_mean,
                    )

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
        self.aggregations = None
        self.resolved_waterbody_ids = None

    def initialize(self) -> None:
        super().initialize()
        self.landsurface_area = None
        self.routing_area = None
        self.integrations = {}
        self.aggregations = {}
        self.resolved_waterbody_ids = []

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
        assert len(self.integrations) == 0

        runner = self.runners[SURROGATE_TYPES.LANDSURFACE.value]
        for feature in self.integrate_features_set:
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

    def store_aggregate(
        self,
        key: str,
        feature: str,
        waterbody_ids: torch.Tensor,
        tensor: torch.Tensor,
    ) -> None:
        assert len(self.aggregations) == 0

        if key not in self.aggregations:
            self.aggregations[key] = {}
        if feature not in self.aggregations[key]:
            self.aggregations[key][feature] = {}

        for waterbody_id in waterbody_ids.unique():
            if waterbody_id == 0:
                continue
            waterbody_id = waterbody_id.item()

            if waterbody_id in self.resolved_waterbody_ids:
                raise ValueError(
                    f"Waterbody ID {waterbody_id} already resolved."
                )

            if waterbody_id not in self.aggregations[key][feature]:
                wtensor = torch.zeros_like(
                    tensor[..., [0], :],
                    dtype=tensor.dtype,
                    device=tensor.device,
                )
                self.aggregations[key][feature][waterbody_id] = wtensor

            selection = waterbody_ids == waterbody_id
            wtensor = tensor[..., selection, :]
            wtensor = wtensor.sum(dim=-2, keepdim=True)
            self.aggregations[key][feature][waterbody_id] += wtensor

    def execute_aggregate(
        self,
        key: str,
        feature_flux: str,
        feature_mean: str,
        waterbody_ids: torch.Tensor,
        waterbody_outs: torch.Tensor,
        tensor_flux: torch.Tensor,
        tensor_mean: torch.tensor,
    ) -> torch.Tensor:
        assert len(self.aggregations) > 0

        area = self.routing_area
        runner = self.runners[SURROGATE_TYPES.ROUTING.value]

        out_indices = torch.nonzero(waterbody_outs, as_tuple=True)[0]

        out_ids = waterbody_ids[out_indices]
        if out_ids.numel() == 0:
            return tensor_flux, tensor_mean

        loader_kwargs = {
            k: v[out_indices] for k, v in self.loader_kwargs.items()
        }

        flux_tensors = []
        mean_tensors = []
        for out_index, out_id in zip(out_indices, out_ids):
            if out_id == 0:
                continue
            out_id = out_id.item()

            warea = area[..., [out_index], :]
            wtensor_flux = self.aggregations[key][feature_flux].pop(out_id)
            wtensor_mean = wtensor_flux * (86400 / warea)  # Flux to mean

            self.resolved_waterbody_ids.append(out_id)

            flux_tensors.append(wtensor_flux)
            mean_tensors.append(wtensor_mean)
        wtensor_flux = torch.concat(flux_tensors, dim=-2)
        wtensor_mean = torch.concat(mean_tensors, dim=-2)

        wtensor_flux = runner.transform(
            tensor=wtensor_flux,
            feature=feature_flux,
            dataset="input",
            **loader_kwargs,
        )
        wtensor_mean = runner.transform(
            tensor=wtensor_mean,
            feature=feature_mean,
            dataset="input",
            **loader_kwargs,
        )

        tensor_flux[..., out_indices, :] = wtensor_flux
        tensor_mean[..., out_indices, :] = wtensor_mean
        return tensor_flux, tensor_mean

    def execute_integrate(
        self,
        **kwargs,
    ) -> torch.Tensor:
        assert len(self.integrations) > 0

        area = self.landsurface_area
        runner = self.runners[SURROGATE_TYPES.ROUTING.value]

        waterbody_ids = None
        waterbody_outs = None
        if (
            self.waterbody_action == "IGNORE"
            or self.waterbody_action == "AGGREGATE"
        ):
            waterbody_ids = self.loader_kwargs["waterbody_ids"]
            waterbody_outs = self.loader_kwargs["waterbody_outs"]

        for key in self.integrate_indices.keys():
            ttensor = kwargs[key]

            ffeatures = self.integrate_indices[key].keys()
            tfeaturest = self.integrate_features[key].values()
            tindicest = self.integrate_indices[key].values()

            for (
                ffeature,
                (tfeature_flux, tfeature_mean),
                (tindex_flux, tindex_mean),
            ) in zip(ffeatures, tfeaturest, tindicest):
                ftensor = self.integrations[ffeature]

                ftensor_flux = ftensor * (area / 86400)  # Mean to flux
                ftensor_mean = ftensor

                if self.waterbody_action == "AGGREGATE":
                    # Aggregate values over waterbody cells per waterbody
                    self.store_aggregate(
                        key=key,
                        feature=tfeature_flux,
                        waterbody_ids=waterbody_ids,
                        tensor=ftensor_flux,
                    )

                ftensor_flux = runner.transform(
                    tensor=ftensor_flux,
                    feature=tfeature_flux,
                    dataset="input",
                    **self.loader_kwargs,
                )

                ftensor_mean = runner.transform(
                    tensor=ftensor_mean,
                    feature=tfeature_mean,
                    dataset="input",
                    **self.loader_kwargs,
                )

                if self.waterbody_action == "AGGREGATE":
                    # Replace waterbody outflow cells with aggregated values
                    ftensor_flux, ftensor_mean = self.execute_aggregate(
                        key=key,
                        feature_flux=tfeature_flux,
                        feature_mean=tfeature_mean,
                        waterbody_ids=waterbody_ids,
                        waterbody_outs=waterbody_outs,
                        tensor_flux=ftensor_flux,
                        tensor_mean=ftensor_mean,
                    )

                if self.waterbody_action == "IGNORE":
                    # Only overwrite features if there is no waterbody
                    selection = waterbody_ids == 0
                    ttensor_river = ttensor[..., selection, :]
                    ttensor_river[..., tindex_flux] = ftensor_flux[
                        ..., selection, 0
                    ]
                    ttensor_river[..., tindex_mean] = ftensor_mean[
                        ..., selection, 0
                    ]
                    ttensor[..., selection, :] = ttensor_river
                elif (
                    self.waterbody_action == "AGGREGATE"
                    or self.waterbody_action == "NONE"
                ):
                    # Always overwrite features
                    ttensor[..., tindex_flux] = ftensor_flux[..., 0]
                    ttensor[..., tindex_mean] = ftensor_mean[..., 0]
                else:
                    raise ValueError(
                        f"Unkown waterbody action {self.waterbody_action}"
                    )

            kwargs[key] = ttensor

        self.integrations = None

        return kwargs

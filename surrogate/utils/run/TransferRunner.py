import torch

from utils.run.IRunner import IRunner
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES
from utils.run.ICombinedRunner import ICombinedRunner


class TransferRunner(ICombinedRunner):

    def __init__(
        self,
        runners: dict[str, IRunner],
        integrate: bool = False,
        integrate_features: dict[str, dict[str, str]] = {},
    ):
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
            runner = self.runners[TRANSFER_TYPES.TRANSFER.value]
            runner.register_run_features(features=self.transfer_features)

            # Store integrate indices
            runner = self.runners[TRANSFER_TYPES.TRANSFEE.value]
            for key in self.integrate_features.keys():
                self.integrate_indices[key] = {}

                ffeatures = self.integrate_features[key].keys()
                tfeatures = self.integrate_features[key].values()
                for ffeature, tfeature in zip(ffeatures, tfeatures):
                    tindex = runner.x_index(tfeature)
                    self.integrate_indices[key][ffeature] = tindex

        self.integrations = None

    def initialize(self):
        super().initialize()
        self.integrations = {}

    def on_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ):
        super().on_runner_run(
            prefix=prefix,
            **kwargs,
        )
        if not self.integrate:
            return
        if prefix != TRANSFER_TYPES.TRANSFER.value:
            return
        self.store_integrate(**kwargs)

    def store_integrate(
        self,
        **kwargs: torch.Tensor,
    ):
        # print("TransferRunner.store_integrate", kwargs.keys())
        assert len(self.integrations) == 0

        runner = self.runners[TRANSFER_TYPES.TRANSFER.value]
        for feature in self.transfer_features:
            # print(f"feature {feature}")
            tensor = kwargs[feature]
            # print(
            #     f"tensor {tensor.shape} {tensor.min():.2f} {tensor.mean():.2f} {tensor.max():.2f}"
            # )
            tensor = runner.detransform(
                tensor=tensor,
                feature=feature,
                dataset="output",
                **self.loader_kwargs,
            )
            # print(
            #     f"tensor {tensor.shape} {tensor.min():.2f} {tensor.mean():.2f} {tensor.max():.2f}"
            # )
            self.integrations[feature] = tensor

    def before_runner_run(
        self,
        prefix: str,
        **kwargs: torch.Tensor,
    ):
        kwargs = super().before_runner_run(prefix=prefix, **kwargs)
        if not self.integrate:
            return kwargs
        if prefix != TRANSFER_TYPES.TRANSFEE.value:
            return kwargs
        kwargs = self.execute_integrate(**kwargs)
        return kwargs

    def execute_integrate(
        self,
        **kwargs: torch.Tensor | None,
    ) -> dict[str, torch.Tensor | None]:
        # print("TransferRunner.execute_integrate", kwargs.keys())
        assert len(self.integrations) > 0

        runner = self.runners[TRANSFER_TYPES.TRANSFEE.value]
        for key in self.integrate_indices.keys():
            ttensor = kwargs[key]

            ffeatures = self.integrate_indices[key].keys()
            tfeatures = self.integrate_features[key].values()
            tindices = list(self.integrate_indices[key].values())

            for ffeature, tfeature, tindex in zip(
                ffeatures, tfeatures, tindices
            ):
                # print(
                #     f"key {key} ffeature {ffeature} tfeature {tfeature} tindex {tindex}"
                # )
                ftensor = self.integrations[ffeature]
                # print(
                #     f"ftensor {ftensor.shape} {ftensor.min():.2f} {ftensor.mean():.2f} {ftensor.max():.2f}"
                # )
                ftensor = runner.transform(
                    tensor=ftensor,
                    feature=tfeature,
                    dataset="input",
                    **self.loader_kwargs,
                )
                # print(
                #     f"ftensor {ftensor.shape} {ftensor.min():.2f} {ftensor.mean():.2f} {ftensor.max():.2f}"
                # )
                ttensor[..., [tindex]] = ftensor[None, ...]

            kwargs[key] = ttensor

        self.integrations = None

        return kwargs

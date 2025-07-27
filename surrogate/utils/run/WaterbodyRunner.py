import torch

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.WaterbodyLoader import WaterbodyLoader
from utils.types.WATERBODY_TYPES import WATERBODY_TYPES


class WaterbodyRunner(ISuperRunner):

    def __init__(
        self, runners: dict[WATERBODY_TYPES, IRunner], loader: WaterbodyLoader
    ) -> None:
        runner = runners[list(WATERBODY_TYPES)[0]]
        super().__init__(runner=runner, loader=loader)

        self.runners = runners

        for runner in self.runners.values():
            if runner == self.runner:
                continue
            runner.deregister_forward_hook(hook=self.on_runner_forward)
            runner.deregister_run_hook(hook=self.on_runner_run)

    def register_run_features(self, features: list[str]) -> None:
        super().register_run_features(features=features)
        for runner in self.runners.values():
            if runner == self.runner:
                continue
            runner.register_run_features(features=features)

    def register_forward_features(self, features: list[str]) -> None:
        super().register_forward_features(features=features)
        for runner in self.runners.values():
            if runner == self.runner:
                continue
            runner.register_forward_features(features=features)

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor,
    ) -> None:

        # Setup
        self.loader.initialize(tensors=kwargs, **loader_kwargs)
        self.initialize()

        # Run
        for index, xs in enumerate(self.loader):
            waterbody_type = self.loader.current_waterbody_type
            current_kwargs = self.loader.current_kwargs
            runner = self.runners[waterbody_type]
            if verbose > 0:
                print(
                    f"running waterbody {index} ({waterbody_type}) out of {len(self.loader)}"
                )

            if self.derive:

                final_storage = None
                if self.final_storage_feature in xs:
                    final_storage = xs.pop(self.final_storage_feature)

                self.prepare_derive(x=xs["x"], final_storage=final_storage)

            runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

    def transform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        waterbody_types: torch.Tensor,
    ) -> torch.Tensor:

        loader = self.loader
        loader.initialize(tensor=tensor, waterbody_types=waterbody_types)

        transforms = []
        for tensors in loader:
            tensor = tensors["tensor"]
            waterbody_type = loader.current_waterbody_type
            runner = self.runners[waterbody_type]
            transform = runner.transform(
                tensor=tensor,
                feature=feature,
                dataset=dataset,
            )
            transforms.append(transform)
        transform = loader.reconstruct(tensor=transforms)
        return transform["tensor"]

    def detransform(
        self,
        feature: str,
        dataset: str,
        tensor: torch.Tensor,
        waterbody_types: torch.Tensor,
    ) -> torch.Tensor:

        loader = self.loader
        loader.initialize(tensor=tensor, waterbody_types=waterbody_types)

        detransforms = []
        for tensors in loader:
            tensor = tensors["tensor"]
            waterbody_type = loader.current_waterbody_type
            runner = self.runners[waterbody_type]
            tensor = runner.detransform(
                tensor=tensor,
                feature=feature,
                dataset=dataset,
            )
            detransforms.append(tensor)
        detransform = loader.reconstruct(tensor=detransforms)
        return detransform["tensor"]

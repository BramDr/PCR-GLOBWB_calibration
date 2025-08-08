import warnings

import torch

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.SequenceLoader import SequenceLoader


class SequenceRunner(ISuperRunner):

    def __init__(
        self,
        runner: IRunner,
        loader: SequenceLoader,
        state_features: list[str],
        final_features: list[str] = [],
    ) -> None:
        super().__init__(runner=runner, loader=loader)

        if len(state_features) == 0:
            warnings.warn(
                "State features are empty, this may lead to unexpected behavior."
            )

        self.final_features = final_features
        self.state_features = state_features

        if len(self.state_features) > 0:
            self.register_run_features(state_features)
        if len(self.final_features) > 0:
            self.register_run_features(self.final_features)

        self.hidden = None
        self.cell = None

    def initialize(self) -> None:
        super().initialize()
        self.hidden = None
        self.cell = None

    def acquire_finals(self) -> dict[str, torch.Tensor]:
        finals = {}
        for feature in self.final_features:
            name = f"final_{feature}"
            sample = self.run_samples[feature][-1].detach()
            finals[name] = sample[-1:, ...]
        return finals

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor | None,
    ) -> None:

        # Setup
        self.loader.initialize(tensors=kwargs, **loader_kwargs)
        self.initialize()

        # Run
        for index, xs in enumerate(self.loader):
            current_kwargs = self.loader.current_kwargs
            if verbose > 0:
                print(f"running sequence {index} out of {len(self.loader)}")

            if index > 0:
                for feature in self.state_features:
                    state = self.run_samples[feature][-1]
                    xs[feature] = state
                finals = self.acquire_finals()
                xs = {**xs, **finals}

            self.runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

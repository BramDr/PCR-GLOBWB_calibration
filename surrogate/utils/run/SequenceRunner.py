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
    ):
        super().__init__(runner=runner, loader=loader)

        if len(state_features) == 0:
            warnings.warn(
                "State features are empty, this may lead to unexpected behavior."
            )

        self.final_features = final_features
        self.state_features = state_features
        self.pop_features = self.final_features + self.state_features

        if len(self.state_features) > 0:
            super().register_run_features(state_features)
        if len(self.final_features) > 0:
            super().register_run_features(self.final_features)

        self.hidden = None
        self.cell = None

    def initialize(self):
        super().initialize()
        self.hidden = None
        self.cell = None

    def register_run_features(self, features: list[str]):
        for feature in features:
            if feature in self.pop_features:
                self.pop_features.remove(feature)
        super().register_run_features(features=features)

    def on_run(self):
        features = []
        for feature, samples in self.run_samples.items():
            if len(samples) == 0:
                features.append(feature)
        for feature in features:
            self.run_samples.pop(feature)
        super().on_run()

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor | None,
    ):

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
                    state = self.run_samples[feature][-1].detach()
                    if feature in self.pop_features:
                        self.run_samples[feature].pop()
                    xs[feature] = state
                for feature in self.final_features:
                    name = f"final_{feature}"
                    final = self.run_samples[feature][-1].detach()
                    if feature in self.pop_features:
                        self.run_samples[feature].pop()
                    xs[name] = final[-1:, ...]

            self.runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

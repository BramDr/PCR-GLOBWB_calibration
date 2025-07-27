import torch
import numpy as np

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.BatchLoader import BatchLoader


class BatchRunner(ISuperRunner):

    def __init__(self, runner: IRunner, loader: BatchLoader) -> None:
        super().__init__(runner=runner, loader=loader)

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
                print(f"running batch {index} out of {len(self.loader)}")

            self.runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

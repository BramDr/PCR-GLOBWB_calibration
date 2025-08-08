import abc
import functools as ft

import torch

from utils.train.ITrainer import ITrainer
from utils.run.TransferRunner import TransferRunner


class ICombinedTrainer(ITrainer, abc.ABC):

    def __init__(
        self,
        runner: TransferRunner,
        trainers: dict[str, ITrainer],
    ) -> None:
        super().__init__()

        self.runner = runner
        self.trainers = trainers

        assert (
            len(self.trainers) > 0
        ), "No trainers provided for TransferSuperTrainer."

        for prefix, trainer in self.trainers.items():
            on_prefix_trainer_train = ft.partial(
                self.on_trainer_train, prefix=prefix
            )
            trainer.register_hook(on_prefix_trainer_train)

        self.ytrues = {}
        self.losses = None
        self.loss_count = None

    def initialize(
        self,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs,
    ) -> None:
        subfeatures = [
            f
            for f in kwargs.keys()
            if not f.startswith(tuple(self.trainers.keys()))
        ]
        assert len(subfeatures) == 0, (
            f"ICombinedTrainer.initialize called with features {subfeatures}, "
            f"but only {self.trainers.keys()} features are allowed."
        )

        # Initialize
        self.losses = {}
        self.loss_count = 0

        for prefix, trainer in self.trainers.items():
            ytrues = {
                k.removeprefix(prefix): v
                for k, v in kwargs.items()
                if k.startswith(prefix)
            }
            if len(ytrues) > 0:
                trainer.initialize(
                    loader_kwargs=loader_kwargs,
                    **ytrues,
                )

    def on_trainer_train(self, prefix: str, loss: torch.Tensor) -> None:
        self.losses[prefix] = loss

        self.loss_count += 1
        if self.loss_count == len(self.trainers):
            self.on_train()

    def on_train(self) -> None:
        losses = [l for l in self.losses.values() if l is not None]
        loss = torch.stack(losses).mean()
        self.losses = None
        super().on_train(loss=loss)

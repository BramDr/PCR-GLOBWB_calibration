import torch

from utils.train.ITrainer import ITrainer
from utils.run.SurrogateRunner import SurrogateRunner
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES


class SurrogateSuperTrainer(ITrainer):

    def __init__(
        self,
        runner: SurrogateRunner,
        trainers: dict[SURROGATE_TYPES, ITrainer],
    ) -> None:
        super().__init__()

        self.runner = runner
        self.trainers = trainers

        assert (
            len(self.trainers) > 0
        ), "No trainers provided for SurrogateSuperTrainer."

        if SURROGATE_TYPES.LANDSURFACE in self.trainers:
            trainer = self.trainers[SURROGATE_TYPES.LANDSURFACE]
            trainer.register_hook(self.on_landsurface_train)

        if SURROGATE_TYPES.ROUTING in self.trainers:
            trainer = self.trainers[SURROGATE_TYPES.Routing]
            trainer.register_hook(self.on_routing_train)

        self.landsurface_ytrues = None
        self.routing_ytrues = None
        self.landsurface_loss = None
        self.routing_loss = None
        self.loss_count = None

    def initialize(self, **kwargs) -> None:
        subfeatures = [
            f
            for f in kwargs.keys()
            if not f.startswith("landsurface_")
            and not f.startswith("routing_")
        ]
        assert len(subfeatures) == 0, (
            f"SurrogateTrainer.initialize called with features {subfeatures}, "
            "but only landsurface and routing features are allowed."
        )

        # Initialize
        self.landsurface_loss = None
        self.routing_loss = None
        self.loss_count = 0

        self.landsurface_ytrues = {
            k.removeprefix("landsurface_"): v
            for k, v in kwargs.items()
            if k.startswith("landsurface_")
        }
        if len(self.landsurface_ytrues) > 0:
            trainer = self.trainers[SURROGATE_TYPES.LANDSURFACE]
            trainer.initialize(ytrues=self.landsurface_ytrues)

        self.routing_ytrues = {
            k.removeprefix("routing_"): v
            for k, v in kwargs.items()
            if k.startswith("routing_")
        }
        if len(self.routing_ytrues) > 0:
            trainer = self.trainers[SURROGATE_TYPES.ROUTING]
            trainer.initialize(ytrues=self.routing_ytrues)

    def on_landsurface_train(self, loss: torch.Tensor) -> None:
        self.landsurface_loss = loss

        self.loss_count += 1
        if self.loss_count == len(self.trainers):
            self.on_train()

    def on_routing_train(self, loss: torch.Tensor) -> None:
        self.routing_loss = loss

        self.loss_count += 1
        if self.loss_count == len(self.trainers):
            self.on_train()

    def on_train(self) -> None:
        losses = [self.landsurface_loss, self.routing_loss]
        losses = [l for l in losses if l is not None]
        loss = torch.stack(losses).mean()
        self.landsurface_loss = None
        self.routing_loss = None
        super().on_train(loss=loss)

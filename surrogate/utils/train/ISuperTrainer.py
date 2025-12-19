import copy
import abc

import torch

from utils.run.IRunner import IRunner
from utils.train.ITrainer import ITrainer


class ISuperTrainer(ITrainer, abc.ABC):

    def __init__(self, runner: IRunner, trainer: ITrainer):
        super().__init__()

        self.runner = runner
        self.trainer = trainer
        self.trainer.register_hook(self.on_trainer_train)

        self.loader = copy.copy(self.runner.loader)

        self.iter = None
        self.loader_count = None

        self.losses = None
        self.loss_count = None

    def initialize(
        self,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs,
    ):
        # Initialize
        self.losses = []
        self.loss_count = 0

        self.loader.initialize(tensors=kwargs, **loader_kwargs)
        self.iter = iter(self.loader)
        self.loader_count = len(self.loader)

        self.load_next()

    def on_trainer_train(self, loss: torch.Tensor):
        assert len(self.losses) <= self.loader_count
        self.losses.append(loss)
        self.load_next()

        self.loss_count += 1
        if self.loss_count == self.loader_count:
            self.on_train()

    def on_train(self):
        loss = torch.stack(self.losses).mean()
        self.losses = None
        self.loss_count = None
        self.loader_count = None
        super().on_train(loss=loss)

    def load_next(self):
        try:
            ytrues = next(self.iter)
            current_kwargs = self.loader.current_kwargs
            self.trainer.initialize(loader_kwargs=current_kwargs, **ytrues)
        except StopIteration:
            self.iter = None

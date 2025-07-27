import torch
import torch.nn as nn
import torch.optim as optim

from utils.run.ModuleRunner import ModuleRunner
from utils.train.ITrainer import ITrainer


class ModuleTrainer(ITrainer):

    def __init__(
        self,
        runner: ModuleRunner,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None = None,
    ) -> None:
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.runner.register_run_features(["y"])
        self.runner.register_run_hook(self.train)

        self.optimize = True

        self.loss = None
        self.ytrue = None

    def train(self, y: torch.Tensor, **kwargs) -> None:
        # Loss
        loss = self.loss_fn(y, self.ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.optimize:
                self.optimizer.step()

        self.ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(self, ytrue: torch.Tensor, **kwargs) -> None:
        # Initialize
        self.loss = None
        self.ytrue = ytrue

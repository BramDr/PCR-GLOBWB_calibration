import pathlib as pl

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
        retaining_graph: bool = False,
    ):
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.retain_graph = retaining_graph

        self.runner.register_run_features(["y"])
        self.runner.register_run_hook(self.train)

        self.optimize = True
        self.device = None
        if optimizer is not None:
            self.device = optimizer.param_groups[0]["params"][0].device

        self.ytrue = None

    def train(
        self,
        y: torch.Tensor,
        **kwargs,
    ):

        if self.device is None:
            self.ytrue = self.ytrue.to(y.device, non_blocking=True)

        # Loss
        loss = self.loss_fn(y, self.ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward(retain_graph=self.retain_graph)
            if self.optimize:
                self.optimizer.step()

        self.ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(
        self,
        ytrue: torch.Tensor,
        loader_kwargs: dict[str, torch.Tensor],
        **kwargs,
    ):
        self.ytrue = ytrue
        if self.device is not None:
            self.ytrue = self.ytrue.to(self.device, non_blocking=True)

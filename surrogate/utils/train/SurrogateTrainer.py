import torch
import torch.nn as nn
import torch.optim as optim

# import torchviz

from utils.train.ITrainer import ITrainer
from utils.run.SurrogateRunner import SurrogateRunner

# from utils.types.SURROGATE_TYPES import SURROGATE_TYPES


class SurrogateTrainer(ITrainer):

    def __init__(
        self,
        runner: SurrogateRunner,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None = None,
    ) -> None:
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.runner.register_run_features(["landsurface_y", "routing_y"])
        self.runner.register_run_hook(self.train)

        self.optimize = True

        self.landsurface_ytrue = None
        self.routing_ytrue = None
        self.landsurface_loss = None
        self.routing_loss = None

    def train(
        self,
        landsurface_y: torch.Tensor,
        routing_y: torch.Tensor,
        **kwargs: torch.Tensor | None,
    ) -> None:
        assert self.landsurface_ytrue is not None, "Uninitialized"
        assert self.routing_ytrue is not None, "Uninitialized"

        # Loss
        y = torch.concat([landsurface_y, routing_y], dim=-1)
        ytrue = torch.concat(
            [self.landsurface_ytrue, self.routing_ytrue], dim=-1
        )
        loss = self.loss_fn(y, ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            if self.optimize:
                loss.backward()
            self.optimizer.step()

        # Clean
        self.landsurface_ytrue = None
        self.routing_ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(
        self,
        landsurface_ytrue: torch.Tensor,
        routing_ytrue: torch.Tensor,
        **kwargs,
    ) -> None:

        self.landsurface_loss = None
        self.routing_loss = None
        self.landsurface_ytrue = landsurface_ytrue
        self.routing_ytrue = routing_ytrue

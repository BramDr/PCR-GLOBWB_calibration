import torch
import torch.nn as nn
import torch.optim as optim

from utils.train.ITrainer import ITrainer
from utils.run.SurrogateRunner import SurrogateRunner
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES


class SurrogateTrainer(ITrainer):

    def __init__(
        self,
        runner: SurrogateRunner,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None = None,
        landsurface_features: list[str] | None = None,
        routing_features: list[str] | None = None,
    ):
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.landsurface_indices = None
        if landsurface_features is not None:
            self.landsurface_indices = []
            for feature in landsurface_features:
                index = runner.y_index(
                    f"{SURROGATE_TYPES.LANDSURFACE.value}{feature}"
                )
                self.landsurface_indices.append(index)

        self.routing_indices = None
        if routing_features is not None:
            self.routing_indices = []
            for feature in routing_features:
                index = runner.y_index(
                    f"{SURROGATE_TYPES.ROUTING.value}{feature}"
                )
                self.routing_indices.append(index)

        run_features = []
        if self.landsurface_indices is not None:
            run_features.append(f"{SURROGATE_TYPES.LANDSURFACE.value}y")
        if self.routing_indices is not None:
            run_features.append(f"{SURROGATE_TYPES.ROUTING.value}y")
        self.runner.register_run_features(run_features)
        self.runner.register_run_hook(self.train)

        self.optimize = True
        self.device = None
        if optimizer is not None:
            self.device = optimizer.param_groups[0]["params"][0].device

        self.landsurface_ytrue = None
        self.routing_ytrue = None

    def train(
        self,
        landsurface_y: torch.Tensor | None = None,
        routing_y: torch.Tensor | None = None,
        **kwargs,
    ):

        ys = []
        ytrues = []

        if self.landsurface_indices is not None:
            landsurface_y = landsurface_y[..., self.landsurface_indices]
            if self.device is None:
                self.landsurface_ytrue = self.landsurface_ytrue.to(
                    landsurface_y.device,
                    non_blocking=True,
                )
            ys.append(landsurface_y)
            ytrues.append(self.landsurface_ytrue)

        if self.routing_indices is not None:
            routing_y = routing_y[..., self.routing_indices]
            if self.device is None:
                self.routing_ytrue = self.routing_ytrue.to(
                    routing_y.device,
                    non_blocking=True,
                )
            ys.append(routing_y)
            ytrues.append(self.routing_ytrue)

        # Loss
        ytrue = torch.cat(ytrues, dim=-1)
        y = torch.cat(ys, dim=-1)
        loss = self.loss_fn(y, ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if self.optimize:
                self.optimizer.step()

        self.landsurface_ytrue = None
        self.routing_ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(
        self,
        loader_kwargs: dict[str, torch.Tensor],
        landsurface_ytrue: torch.Tensor | None = None,
        routing_ytrue: torch.Tensor | None = None,
        **kwargs,
    ):
        self.landsurface_ytrue = landsurface_ytrue
        self.routing_ytrue = routing_ytrue

        if self.landsurface_ytrue is not None:
            if self.device is not None:
                self.landsurface_ytrue = self.landsurface_ytrue.to(
                    self.device,
                    non_blocking=True,
                )
        if self.routing_ytrue is not None:
            if self.device is not None:
                self.routing_ytrue = self.routing_ytrue.to(
                    self.device,
                    non_blocking=True,
                )

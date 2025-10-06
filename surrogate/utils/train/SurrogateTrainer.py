import torch
import torch.nn as nn
import torch.optim as optim

from utils.train.ITrainer import ITrainer
from utils.run.SurrogateRunner import SurrogateRunner


class SurrogateTrainer(ITrainer):

    def __init__(
        self,
        runner: SurrogateRunner,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None = None,
        retaining_graph: bool = False,
    ) -> None:
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.retain_graph = retaining_graph

        self.runner.register_run_features(["landsurface_y", "routing_y"])
        self.runner.register_run_hook(self.train)

        self.optimize = True
        self.device = None
        if optimizer is not None:
            self.device = optimizer.param_groups[0]["params"][0].device

        self.landsurface_ytrue = None
        self.routing_ytrue = None

    def train(
        self,
        landsurface_y: torch.Tensor,
        routing_y: torch.Tensor,
        **kwargs,
    ) -> None:

        if self.device is None:
            self.landsurface_ytrue = self.landsurface_ytrue.to(
                landsurface_y.device,
                non_blocking=True,
            )
            self.routing_ytrue = self.routing_ytrue.to(
                routing_y.device,
                non_blocking=True,
            )

        # Loss
        ytrue = torch.cat([self.landsurface_ytrue, self.routing_ytrue], dim=-1)
        y = torch.cat([landsurface_y, routing_y], dim=-1)
        loss = self.loss_fn(y, ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            # graph_file = pl.Path("loss_graph.pdf")
            # if graph_file.exists():
            #     graph_file.unlink()
            # graph = tv.make_dot(loss)
            # graph.render(graph_file.stem, format="pdf", cleanup=True)
            loss.backward(retain_graph=self.retain_graph)
            if self.optimize:
                self.optimizer.step()

        self.ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(
        self,
        landsurface_ytrue: torch.Tensor,
        routing_ytrue: torch.Tensor,
        loader_kwargs: dict[str, torch.Tensor],
        **kwargs,
    ) -> None:
        self.landsurface_ytrue = landsurface_ytrue
        self.routing_ytrue = routing_ytrue
        if self.device is not None:
            self.landsurface_ytrue = self.landsurface_ytrue.to(
                self.device,
                non_blocking=True,
            )
            self.routing_ytrue = self.routing_ytrue.to(
                self.device,
                non_blocking=True,
            )

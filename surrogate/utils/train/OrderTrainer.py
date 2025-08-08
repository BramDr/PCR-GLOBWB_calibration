import pathlib as pl

import torch
import torch.nn as nn
import torch.optim as optim

# import torchviz as tv

from utils.train.ITrainer import ITrainer
from utils.run.OrderRunner import OrderRunner


class OrderTrainer(ITrainer):

    def __init__(
        self,
        runner: OrderRunner,
        loss_fn: nn.Module,
        train_feature: str,
        optimizer: optim.Optimizer | None = None,
        retaining_graph: bool = False,
    ) -> None:
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.train_feature = train_feature
        self.optimizer = optimizer
        self.retain_graph = retaining_graph

        self.runner.register_run_features([self.train_feature])
        self.runner.register_run_hook(self.train)

        self.optimize = True

        self.loss = None
        self.ytrue = None
        self.orders = None

    def train(self, **kwargs) -> None:

        max_order = torch.max(self.orders)
        max_selection = self.orders == max_order
        max_index = torch.nonzero(max_selection)[0]
        assert len(max_index) == 1, "There should be exactly one max order."
        max_index = max_index.item()

        # Loss
        y = kwargs[self.train_feature]
        y = y[..., [max_index], :]
        loss = self.loss_fn(y, self.ytrue)

        # Optimize
        if self.optimizer is not None:
            self.optimizer.zero_grad(set_to_none=True)
            # graph_file = pl.Path("loss_graph.dot")
            # if graph_file.exists():
            #     graph_file.unlink()
            # graph = tv.make_dot(loss)
            # graph.render(graph_file)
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
    ) -> None:
        # Initialize
        self.loss = None
        self.ytrue = ytrue.cuda(non_blocking=True)
        self.orders = loader_kwargs["orders"]

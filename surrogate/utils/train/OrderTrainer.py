import torch
import torch.nn as nn
import torch.optim as optim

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
    ):
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.train_feature = train_feature
        self.optimizer = optimizer
        self.retain_graph = retaining_graph

        self.runner.register_run_features([self.train_feature])
        self.runner.register_run_hook(self.train)

        self.optimize = True
        self.device = None
        if optimizer is not None:
            self.device = optimizer.param_groups[0]["params"][0].device

        self.ytrue = None
        self.orders = None

    def train(self, **kwargs):

        y = kwargs[self.train_feature]
        if self.device is None:
            self.ytrue = self.ytrue.to(y.device, non_blocking=True)

        # Select
        max_order = torch.max(self.orders)
        max_selection = self.orders == max_order
        max_index = torch.nonzero(max_selection)[0]
        assert len(max_index) == 1, "There should be exactly one max order."
        max_index = max_index.item()
        y = y[..., [max_index], :]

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
        self.orders = loader_kwargs["orders"]
        self.ytrue = ytrue
        if self.device is not None:
            self.ytrue = self.ytrue.to(self.device, non_blocking=True)

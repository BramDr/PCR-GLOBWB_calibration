import torch
import torch.nn as nn
import torch.optim as optim

from utils.train.ITrainer import ITrainer
from utils.run.TransferRunner import TransferRunner
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES


class TransferTrainer(ITrainer):

    def __init__(
        self,
        runner: TransferRunner,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None = None,
        transfer_features: list[str] | None = None,
        transfee_features: list[str] | None = None,
    ):
        super().__init__()

        self.runner = runner
        self.loss_fn = loss_fn
        self.optimizer = optimizer

        self.transfer_indices = None
        if transfer_features is not None:
            self.transfer_indices = []
            for feature in transfer_features:
                index = runner.y_index(
                    f"{TRANSFER_TYPES.TRANSFER.value}{feature}"
                )
                self.transfer_indices.append(index)

        self.transfee_indices = None
        if transfee_features is not None:
            self.transfee_indices = []
            for feature in transfee_features:
                index = runner.y_index(
                    f"{TRANSFER_TYPES.TRANSFEE.value}{feature}"
                )
                self.transfee_indices.append(index)

        run_features = []
        if self.transfer_indices is not None:
            run_features.append(f"{TRANSFER_TYPES.TRANSFER.value}y")
        if self.transfee_indices is not None:
            run_features.append(f"{TRANSFER_TYPES.TRANSFEE.value}y")
        self.runner.register_run_features(run_features)
        self.runner.register_run_hook(self.train)

        self.optimize = True
        self.device = None
        if optimizer is not None:
            self.device = optimizer.param_groups[0]["params"][0].device

        self.transfer_ytrue = None
        self.transfee_ytrue = None

    def train(
        self,
        transfer_y: torch.Tensor | None = None,
        transfee_y: torch.Tensor | None = None,
        **kwargs,
    ):

        ys = []
        ytrues = []

        if self.transfer_indices is not None:
            transfer_y = transfer_y[..., self.transfer_indices]
            if self.device is None:
                self.transfer_ytrue = self.transfer_ytrue.to(
                    transfer_y.device,
                    non_blocking=True,
                )
            ys.append(transfer_y)
            ytrues.append(self.transfer_ytrue)

        if self.transfee_indices is not None:
            transfee_y = transfee_y[..., self.transfee_indices]
            if self.device is None:
                self.transfee_ytrue = self.transfee_ytrue.to(
                    transfee_y.device,
                    non_blocking=True,
                )
            ys.append(transfee_y)
            ytrues.append(self.transfee_ytrue)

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

        self.transfer_ytrue = None
        self.transfee_ytrue = None

        # Hook
        loss = loss.detach()
        self.on_train(loss)

    def initialize(
        self,
        loader_kwargs: dict[str, torch.Tensor],
        transfer_ytrue: torch.Tensor | None = None,
        transfee_ytrue: torch.Tensor | None = None,
        **kwargs,
    ):
        self.transfer_ytrue = transfer_ytrue
        self.transfee_ytrue = transfee_ytrue

        if self.transfer_ytrue is not None:
            if self.device is not None:
                self.transfer_ytrue = self.transfer_ytrue.to(
                    self.device,
                    non_blocking=True,
                )
        if self.transfee_ytrue is not None:
            if self.device is not None:
                self.transfee_ytrue = self.transfee_ytrue.to(
                    self.device,
                    non_blocking=True,
                )

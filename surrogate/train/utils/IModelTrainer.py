import abc
import copy
import time
from typing import Iterable, Iterator

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.distributed as dist
import torch.nn.parallel as parallel

from nn.IModel import IModel
from utils.train.ITrainer import ITrainer


class IModelTrainer(abc.ABC):

    def __init__(
        self,
        trainer: ITrainer,
        validater: ITrainer,
        model: IModel,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler.LRScheduler | None = None,
    ):

        self.trainer = trainer
        self.validater = validater

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.distributed = isinstance(
            self.model, parallel.DistributedDataParallel
        )

        self.trainer.register_hook(self.on_trainer_forward)
        self.validater.register_hook(self.on_validater_forward)

        self.train_losses = None
        self.validate_losses = None
        self.best_model = None
        self.best_loss = float("inf")

    def on_trainer_forward(self, loss: torch.Tensor):
        self.train_losses.append(loss)

    def on_validater_forward(self, loss: torch.Tensor):
        self.validate_losses.append(loss)

    def initialize(self, **kwargs):
        self.train_losses = []
        self.validate_losses = []
        self.best_model = None
        self.best_loss = float("inf")

    def make_iterable(self, **kwargs):
        iterable_kwargs = {}
        for key, value in kwargs.items():
            if value is None:
                iterable_kwargs[key] = None
            elif isinstance(value, torch.Tensor):
                iterable_kwargs[key] = [value]
            else:
                if not isinstance(value, Iterable):
                    raise TypeError(
                        f"Expected {key} to be an Iterable or None, got {type(value)}"
                    )
                iterable_kwargs[key] = value
        return iterable_kwargs

    def _run_iterable(
        self,
        length: int,
        loader_kwargs: dict[str, Iterator[torch.Tensor]],
        trainer: ITrainer,
        verbose: int,
        **kwargs: Iterator[torch.Tensor],
    ):
        for index in range(length):
            if (verbose > 1) and (length > 1):
                print(f"Iterable data {index} out of {length}")

            ptime = time.perf_counter()

            xs = {k: next(v) for k, v in kwargs.items()}
            loaders = {k: next(v) for k, v in loader_kwargs.items()}

            for k, x in xs.items():
                if torch.isnan(x).any():
                    raise ValueError(f"NaNs detected in training data {k}")

            ytrues = {k: v for k, v in xs.items() if k.endswith("ytrue")}
            xs = {k: v for k, v in xs.items() if not k.endswith("ytrue")}

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Preparation took {ptime:.2f} seconds")

            ptime = time.perf_counter()

            # Train
            trainer.initialize(
                **ytrues,
                loader_kwargs=loaders,
            )
            trainer.runner.run(
                **xs,
                loader_kwargs=loaders,
                verbose=verbose - 1,
            )

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Running took {ptime:.2f} seconds")

    def _run_training(
        self,
        loader_kwargs: dict[str, Iterable[torch.Tensor]],
        verbose: int,
        **kwargs: Iterable[torch.Tensor],
    ):
        template_key = next(iter(kwargs.keys()))
        template_len = len(kwargs[template_key])
        kwargs = {k: iter(v) for k, v in kwargs.items()}
        loader_kwargs = {k: iter(v) for k, v in loader_kwargs.items()}

        with torch.enable_grad():
            ptime = time.perf_counter()

            self._run_iterable(
                length=template_len,
                loader_kwargs=loader_kwargs,
                trainer=self.trainer,
                verbose=verbose,
                **kwargs,
            )

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Training took {ptime:.2f} seconds")

    def _run_validation(
        self,
        loader_kwargs: dict[str, Iterable[torch.Tensor]],
        verbose: int,
        **kwargs: Iterable[torch.Tensor],
    ):
        template_key = next(iter(kwargs.keys()))
        template_len = len(kwargs[template_key])
        kwargs = {k: iter(v) for k, v in kwargs.items()}
        loader_kwargs = {k: iter(v) for k, v in loader_kwargs.items()}

        with torch.inference_mode():
            ptime = time.perf_counter()

            self._run_iterable(
                length=template_len,
                loader_kwargs=loader_kwargs,
                trainer=self.validater,
                verbose=verbose,
                **kwargs,
            )

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Validation took {ptime:.2f} seconds")

    def _register_loss(
        self,
    ) -> tuple[float, float, float | None]:

        train_loss = torch.stack(self.train_losses).mean().item()
        loss = train_loss

        validate_loss = None
        if len(self.validate_losses) > 0:
            validate_loss = torch.stack(self.validate_losses).mean().item()
            loss = validate_loss

        if loss < self.best_loss:
            self.best_loss = loss
            self.best_model = copy.deepcopy(self.model)

        return loss, train_loss, validate_loss

    def _register_loss_distributed(
        self,
    ) -> tuple[float, float, float | None]:

        train_loss_sum = torch.stack(self.train_losses).sum()
        train_loss_count = torch.tensor(len(self.train_losses))
        validate_loss_sum = torch.tensor(0.0)
        validate_loss_count = torch.tensor(0)
        if len(self.validate_losses) > 0:
            validate_loss_sum = torch.stack(self.validate_losses).sum()
            validate_loss_count = torch.tensor(len(self.validate_losses))

        train_loss_sum = train_loss_sum.to(dist.get_rank())
        train_loss_count = train_loss_count.to(dist.get_rank())
        validate_loss_sum = validate_loss_sum.to(dist.get_rank())
        validate_loss_count = validate_loss_count.to(dist.get_rank())

        dist.all_reduce(train_loss_sum)
        dist.all_reduce(train_loss_count)
        dist.all_reduce(validate_loss_sum)
        dist.all_reduce(validate_loss_count)

        train_loss = (train_loss_sum / train_loss_count).item()
        loss = train_loss

        validate_loss = None
        if validate_loss_count > 0:
            validate_loss = (validate_loss_sum / validate_loss_count).item()
            loss = validate_loss

        if loss < self.best_loss:
            self.best_loss = loss
            self.best_model = copy.deepcopy(self.model)

        return loss, train_loss, validate_loss

    def _report(
        self,
        epoch: int,
        train_loss: float,
        validate_loss: float | None,
        loss: float,
        verbose: int = 0,
    ):
        # Report
        if verbose > 0:
            reporting = f"epoch: {epoch}, train loss: {train_loss:.2e}"
            if validate_loss is not None:
                reporting += f", validate loss: {validate_loss:.2e}"
            reporting += f", loss: {self.best_loss:.2e}"
            if self.scheduler is not None:
                reporting += (
                    f", learn rate: {self.scheduler.get_last_lr()[0]:.2e}"
                )
            if self.best_loss == loss:
                reporting += " *checkpoint*"
            print(reporting, flush=True)

    def run(
        self,
        nepochs: int,
        train_loader_kwargs: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]]
        ) = {},
        validate_loader_kwargs: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]]
        ) = {},
        verbose: int = 0,
        **kwargs,
    ):

        self.initialize()
        kwargs = self.make_iterable(**kwargs)
        train_loader_kwargs = self.make_iterable(**train_loader_kwargs)
        validate_loader_kwargs = self.make_iterable(**validate_loader_kwargs)
        train_kwargs = {
            k.replace("train_", ""): v
            for k, v in kwargs.items()
            if k.startswith("train_")
        }
        validate_kwargs = {
            k.replace("validate_", ""): v
            for k, v in kwargs.items()
            if k.startswith("validate_")
        }

        # Run
        for epoch in range(nepochs):

            # Train
            self._run_training(
                loader_kwargs=train_loader_kwargs,
                verbose=verbose,
                **train_kwargs,
            )

            # Validate
            run_validate = all(x is not None for x in validate_kwargs.values())
            if run_validate:
                self._run_validation(
                    loader_kwargs=validate_loader_kwargs,
                    verbose=verbose,
                    **validate_kwargs,
                )

            # Register
            if not self.distributed:
                loss, train_loss, validate_loss = self._register_loss()
            else:
                loss, train_loss, validate_loss = (
                    self._register_loss_distributed()
                )

            # Report
            self._report(
                epoch=epoch,
                train_loss=train_loss,
                validate_loss=validate_loss,
                loss=loss,
                verbose=verbose,
            )

            self.train_losses = []
            self.validate_losses = []

            # Scheduler
            if self.scheduler is not None:
                self.scheduler.step()

        # Return
        return self.best_loss, self.best_model

    def __repr__(self):
        string = f"{type(self).__name__}"
        string += f" with trainer [{type(self.loss_fn).__name__} loss_fn and {type(self.optimizer).__name__} optimizer]"
        string += f" and validater [{type(self.loss_fn).__name__} loss_fn]"
        return string

import abc
import copy
from typing import Iterable

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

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
    ) -> None:

        self.trainer = trainer
        self.validater = validater

        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.trainer.register_hook(self.on_trainer_forward)
        self.validater.register_hook(self.on_validater_forward)

        self.train_losses = None
        self.validate_losses = None
        self.best_model = None
        self.best_loss = float("inf")

    def on_trainer_forward(self, loss: torch.Tensor) -> None:
        self.train_losses.append(loss)

    def on_validater_forward(self, loss: torch.Tensor) -> None:
        self.validate_losses.append(loss)

    def initialize(self, **kwargs) -> None:
        self.train_losses = []
        self.validate_losses = []
        self.best_model = None
        self.best_loss = float("inf")

    def make_iterable(self, **kwargs) -> None:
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

    def run(
        self,
        nepochs: int,
        loader_kwargs: dict[str, torch.Tensor] = {},
        verbose: int = 0,
        **kwargs,
    ) -> None:

        self.initialize()
        kwargs = self.make_iterable(**kwargs)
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

            template_key = next(iter(train_kwargs.keys()))
            template_len = len(train_kwargs[template_key])
            train_kwargs_iter = {k: iter(v) for k, v in train_kwargs.items()}

            with torch.enable_grad():
                for index in range(template_len):
                    if (verbose > 1) and (template_len > 1):
                        print(f"training data {index} out of {template_len}")

                    xs = {k: next(v) for k, v in train_kwargs_iter.items()}

                    for k, x in xs.items():
                        if torch.isnan(x).any():
                            raise ValueError(
                                f"NaNs detected in training data {k}"
                            )

                    ytrues = {k: xs[k] for k in xs if k.endswith("ytrue")}
                    xs = {
                        k: v for k, v in xs.items() if not k.endswith("ytrue")
                    }

                    # Train
                    self.trainer.initialize(**ytrues, **loader_kwargs)
                    self.trainer.runner.run(**xs, verbose=verbose - 1)

            # Validate
            run_validate = all(x is not None for x in validate_kwargs.values())
            if run_validate:

                template_key = next(iter(validate_kwargs.keys()))
                template_len = len(validate_kwargs[template_key])
                validate_kwargs_iter = {
                    k: iter(v) for k, v in validate_kwargs.items()
                }

                with torch.inference_mode():
                    for index in range(template_len):
                        if (verbose > 1) and (template_len > 1):
                            print(
                                f"validation data {index} out of {template_len}"
                            )

                        xs = {
                            k: next(v) for k, v in validate_kwargs_iter.items()
                        }
                        for k, x in xs.items():
                            if torch.isnan(x).any():
                                raise ValueError(
                                    f"NaNs detected in validation data {k}"
                                )

                        ytrues = {k: xs[k] for k in xs if k.endswith("ytrue")}
                        xs = {
                            k: v
                            for k, v in xs.items()
                            if not k.endswith("ytrue")
                        }

                        self.validater.initialize(**ytrues, **loader_kwargs)
                        self.validater.runner.run(**xs, verbose=verbose - 1)

            # Register
            train_loss = torch.stack(self.train_losses).mean().item()
            loss = train_loss

            validate_loss = None
            if len(self.validate_losses) > 0:
                validate_loss = torch.stack(self.validate_losses).mean().item()
                loss = validate_loss

            if loss < self.best_loss:
                self.best_loss = loss
                self.best_model = copy.deepcopy(self.model)

            self.train_losses = []
            self.validate_losses = []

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
                print(reporting)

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

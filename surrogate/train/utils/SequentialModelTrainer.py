from typing import Iterable

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from nn.IModel import IModel

from utils.sample.BatchSampler import BatchSampler
from utils.sample.SequenceSampler import SequenceSampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.run.ModuleRunner import ModuleRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner

from utils.train.ModuleTrainer import ModuleTrainer
from utils.train.SequenceSuperTrainer import SequenceSuperTrainer
from utils.train.BatchSuperTrainer import BatchSuperTrainer

from train.utils.IModelTrainer import IModelTrainer


class SequentialModelTrainer(IModelTrainer):

    def __init__(
        self,
        model: IModel,
        sample_size: int,
        sequence_size: int,
        spinup_steps: int,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler.LRScheduler | None = None,
        gpu: int = 0,
    ) -> None:

        trainer = self.build_trainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            sample_size=sample_size,
            sequence_size=sequence_size,
            spinup_steps=spinup_steps,
            gpu=gpu,
        )

        validater = self.build_trainer(
            model=model,
            loss_fn=loss_fn,
            optimizer=None,
            sample_size=sample_size,
            sequence_size=sequence_size,
            spinup_steps=spinup_steps,
            gpu=gpu,
        )

        super().__init__(
            trainer=trainer,
            validater=validater,
            model=model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    def build_trainer(
        self,
        model: IModel,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None,
        sample_size: int,
        sequence_size: int,
        spinup_steps: int,
        gpu: int = 0,
    ) -> SequenceSuperTrainer:

        model_runner = ModuleRunner(model=model)
        model_trainer = ModuleTrainer(
            runner=model_runner, loss_fn=loss_fn, optimizer=optimizer
        )

        batch_sampler = BatchSampler(
            batch_size=sample_size,
            shuffle=optimizer is not None,
        )
        batch_loader = BatchLoader(sampler=batch_sampler)
        batch_runner = BatchRunner(runner=model_runner, loader=batch_loader)
        batch_trainer = BatchSuperTrainer(
            runner=batch_runner, trainer=model_trainer
        )

        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_loader = GpuPrefetcher(loader=sequence_loader, gpu=gpu)
        sequence_runner = SequenceRunner(
            runner=batch_runner,
            loader=sequence_loader,
            state_features=["hidden", "cell"],
        )
        sequence_trainer = SequenceSuperTrainer(
            runner=sequence_runner,
            trainer=batch_trainer,
            spinup_steps=spinup_steps,
        )

        return sequence_trainer

    def run(
        self,
        nepochs: int,
        train_x: torch.Tensor | Iterable[torch.Tensor],
        train_ytrue: torch.Tensor | Iterable[torch.Tensor],
        validate_x: torch.Tensor | Iterable[torch.Tensor] | None = None,
        validate_ytrue: torch.Tensor | Iterable[torch.Tensor] | None = None,
        verbose: int = 0,
    ) -> None:
        return super().run(
            nepochs=nepochs,
            train_x=train_x,
            train_ytrue=train_ytrue,
            validate_x=validate_x,
            validate_ytrue=validate_ytrue,
            verbose=verbose,
        )

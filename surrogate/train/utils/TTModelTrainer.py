from typing import Iterable
import warnings

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from nn.IModel import IModel

from utils.sample.SequenceSampler import SequenceSampler
from utils.sample.BatchSampler import BatchSampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.types.TRANSFER_TYPES import TRANSFER_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.TransferRunner import TransferRunner

from utils.train.TransferTrainer import TransferTrainer
from utils.train.BatchSuperTrainer import BatchSuperTrainer
from utils.train.SequenceSuperTrainer import SequenceSuperTrainer

from train.utils.IModelTrainer import IModelTrainer
from train.utils.TrainFeatures import (
    transfer_landsurface_integrate_features,
)


class TTModelTrainer(IModelTrainer):

    def __init__(
        self,
        transfer_model: IModel,
        transfee_model: IModel,
        sample_size: int,
        sequence_size: int,
        gpu_sample_size: int,
        spinup_steps: int,
        integrate_transfer: bool,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler.LRScheduler | None = None,
        transfee_ytrue_features: list[str] | None = None,
        transfer_ytrue_features: list[str] | None = None,
        gpu: int = 0,
    ):

        trainer = self.build_trainer(
            transfer_model=transfer_model,
            transfee_model=transfee_model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu_sample_size=gpu_sample_size,
            spinup_steps=spinup_steps,
            integrate_transfer=integrate_transfer,
            transfer_ytrue_features=transfer_ytrue_features,
            transfee_ytrue_features=transfee_ytrue_features,
            gpu=gpu,
        )

        validater = self.build_trainer(
            transfer_model=transfer_model,
            transfee_model=transfee_model,
            loss_fn=loss_fn,
            optimizer=None,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu_sample_size=gpu_sample_size,
            spinup_steps=spinup_steps,
            integrate_transfer=integrate_transfer,
            transfer_ytrue_features=transfer_ytrue_features,
            transfee_ytrue_features=transfee_ytrue_features,
            gpu=gpu,
        )

        super().__init__(
            trainer=trainer,
            validater=validater,
            model=transfer_model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
        )

    def build_trainer(
        self,
        transfer_model: IModel,
        transfee_model: IModel,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None,
        sample_size: int,
        sequence_size: int,
        gpu_sample_size: int,
        spinup_steps: int,
        integrate_transfer: bool,
        transfer_ytrue_features: list[str] | None,
        transfee_ytrue_features: list[str] | None,
        gpu: int = 0,
    ) -> SequenceSuperTrainer:

        for key in list(transfer_landsurface_integrate_features.keys()):
            for feature in list(
                transfer_landsurface_integrate_features[key].keys()
            ):
                if feature in transfer_model.output_features:
                    continue
                warnings.warn(
                    f"Feature {feature} not found in transfer model output features. Skipping integration for this feature.",
                    category=RuntimeWarning,
                )
                transfer_landsurface_integrate_features[key].pop(feature)

        # Transfer
        transfer_runners = {}

        # Transfer
        model_runner = ModuleRunner(model=transfer_model)
        transfer_runners[TRANSFER_TYPES.TRANSFER] = model_runner

        # Transfee
        model_runner = ModuleRunner(model=transfee_model)
        transfer_runners[TRANSFER_TYPES.TRANSFEE] = model_runner

        # Transfer
        transfer_runner = TransferRunner(
            runners=transfer_runners,
            integrate=integrate_transfer,
            integrate_features=transfer_landsurface_integrate_features,
        )
        transfer_trainer = TransferTrainer(
            runner=transfer_runner,
            loss_fn=loss_fn,
            optimizer=optimizer,
            transfer_features=transfer_ytrue_features,
            transfee_features=transfee_ytrue_features,
        )

        # Batch
        batch_sampler = BatchSampler(
            batch_size=sample_size,
            shuffle=optimizer is not None,
        )
        batch_loader = BatchLoader(sampler=batch_sampler, clone=True)
        batch_runner = BatchRunner(runner=transfer_runner, loader=batch_loader)
        batch_trainer = BatchSuperTrainer(
            runner=batch_runner,
            trainer=transfer_trainer,
        )

        # GPU Batch
        gpu_batch_sampler = BatchSampler(
            batch_size=gpu_sample_size,
            shuffle=optimizer is not None,
        )
        gpu_batch_loader = BatchLoader(sampler=gpu_batch_sampler)
        gpu_batch_loader = GpuPrefetcher(loader=gpu_batch_loader, gpu=gpu)
        gpu_batch_runner = BatchRunner(
            runner=batch_runner, loader=gpu_batch_loader
        )
        gpu_batch_trainer = BatchSuperTrainer(
            runner=gpu_batch_runner,
            trainer=batch_trainer,
        )

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            runner=gpu_batch_runner,
            loader=sequence_loader,
            state_features=[
                "transfee_hidden",
                "transfee_cell",
            ],
        )
        sequence_trainer = SequenceSuperTrainer(
            runner=sequence_runner,
            trainer=gpu_batch_trainer,
            spinup_steps=spinup_steps,
        )

        return sequence_trainer

    def run(
        self,
        nepochs: int,
        train_transfer_x: torch.Tensor | Iterable[torch.Tensor],
        train_transfee_x: torch.Tensor | Iterable[torch.Tensor],
        train_transfee_ytrue: torch.Tensor | Iterable[torch.Tensor],
        train_details: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]]
        ),
        validate_transfer_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_transfee_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_transfee_ytrue: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_details: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]] | None
        ) = None,
        verbose: int = 0,
    ):

        required_details = [
            "waterbody_ids",
            "waterbody_outs",
        ]

        return super().run(
            nepochs=nepochs,
            train_transfer_x=train_transfer_x,
            train_transfee_x=train_transfee_x,
            train_transfee_ytrue=train_transfee_ytrue,
            train_loader_kwargs={
                k: train_details[k] for k in required_details
            },
            validate_transfer_x=validate_transfer_x,
            validate_transfee_x=validate_transfee_x,
            validate_transfee_ytrue=validate_transfee_ytrue,
            validate_loader_kwargs={
                k: validate_details[k]
                for k in required_details
                if validate_details is not None
            },
            verbose=verbose,
        )

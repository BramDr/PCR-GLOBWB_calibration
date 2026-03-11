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

from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.TransferRunner import TransferRunner
from utils.run.SurrogateRunner import SurrogateRunner

from utils.train.SurrogateTrainer import SurrogateTrainer
from utils.train.TransferSuperTrainer import TransferSuperTrainer
from utils.train.BatchSuperTrainer import BatchSuperTrainer
from utils.train.SequenceSuperTrainer import SequenceSuperTrainer

from train.utils.IModelTrainer import IModelTrainer
from train.utils.TrainFeatures import (
    derive_features,
    transfer_integrate_features,
    surrogate_integrate_features,
)


class TSRModelTrainer(IModelTrainer):

    def __init__(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        routing_model: IModel,
        sample_size: int,
        sequence_size: int,
        gpu_sample_size: int,
        spinup_steps: int,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler.LRScheduler | None = None,
        landsurface_ytrue_features: list[str] | None = None,
        routing_ytrue_features: list[str] | None = None,
        gpu: int = 0,
    ):

        trainer = self.build_trainer(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            loss_fn=loss_fn,
            optimizer=optimizer,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu_sample_size=gpu_sample_size,
            spinup_steps=spinup_steps,
            integrate_transfer=integrate_transfer,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            landsurface_ytrue_features=landsurface_ytrue_features,
            routing_ytrue_features=routing_ytrue_features,
            gpu=gpu,
        )

        validater = self.build_trainer(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            loss_fn=loss_fn,
            optimizer=None,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu_sample_size=gpu_sample_size,
            spinup_steps=spinup_steps,
            integrate_transfer=integrate_transfer,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            landsurface_ytrue_features=landsurface_ytrue_features,
            routing_ytrue_features=routing_ytrue_features,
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
        landsurface_model: IModel,
        routing_model: IModel,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer | None,
        sample_size: int,
        sequence_size: int,
        gpu_sample_size: int,
        spinup_steps: int,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        landsurface_ytrue_features: list[str] | None,
        routing_ytrue_features: list[str] | None,
        gpu: int = 0,
    ) -> SequenceSuperTrainer:

        final_features = []
        if derive_discharge:
            final_features = [f"transfee_routing_{derive_features["storage"]}"]

        waterbody_action_surrogate = "NONE"
        if integrate_surrogate:
            waterbody_action_surrogate = "IGNORE"

        for key in transfer_integrate_features.keys():
            features = transfer_integrate_features[key].keys()
            for feature in features:
                if feature in transfer_model.output_features:
                    continue
                warnings.warn(
                    f"Feature {feature} not found in transfer model output features. Skipping integration for this feature."
                )
                transfer_integrate_features[key].pop(feature)

        # Transfer
        transfer_runners = {}
        transfer_trainers = {}

        # Transfer
        model_runner = ModuleRunner(model=transfer_model)
        transfer_runners[TRANSFER_TYPES.TRANSFER] = model_runner

        # Surrogate
        surrogate_runners = {}

        # Landsurface
        model_runner = ModuleRunner(model=landsurface_model)
        surrogate_runners[SURROGATE_TYPES.LANDSURFACE] = model_runner

        # Routing
        model_runner = ModuleRunner(model=routing_model)
        if derive_discharge:
            model_runner = DerivedRunner(
                runner=model_runner,
                input_influx_features=derive_features["input"]["influx"],
                input_outflux_features=derive_features["input"]["outflux"],
                storage_feature=derive_features["storage"],
                output_influx_features=derive_features["output"]["influx"],
                output_outflux_features=derive_features["output"]["outflux"],
                derive_feature=derive_features["derive"],
            )
        surrogate_runners[SURROGATE_TYPES.ROUTING] = model_runner

        # Surrogate
        surrogate_runner = SurrogateRunner(
            runners=surrogate_runners,
            integrate=integrate_surrogate,
            waterbody_action=waterbody_action_surrogate,
            integrate_features=surrogate_integrate_features,
        )
        surrogate_trainer = SurrogateTrainer(
            runner=surrogate_runner,
            loss_fn=loss_fn,
            optimizer=optimizer,
            landsurface_features=landsurface_ytrue_features,
            routing_features=routing_ytrue_features,
        )
        transfer_runners[TRANSFER_TYPES.TRANSFEE] = surrogate_runner
        transfer_trainers[TRANSFER_TYPES.TRANSFEE] = surrogate_trainer

        # Transfer
        transfer_runner = TransferRunner(
            runners=transfer_runners,
            integrate=integrate_transfer,
            integrate_features=transfer_integrate_features,
        )
        transfer_trainer = TransferSuperTrainer(
            runner=transfer_runner,
            trainers=transfer_trainers,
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
                "transfee_landsurface_hidden",
                "transfee_landsurface_cell",
                "transfee_routing_hidden",
                "transfee_routing_cell",
            ],
            final_features=final_features,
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
        train_landsurface_x: torch.Tensor | Iterable[torch.Tensor],
        train_routing_x: torch.Tensor | Iterable[torch.Tensor],
        train_details: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]]
        ),
        validate_transfer_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_landsurface_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_routing_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_details: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]] | None
        ) = None,
        train_landsurface_ytrue: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        train_routing_ytrue: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_landsurface_ytrue: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_routing_ytrue: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        verbose: int = 0,
    ):

        required_details = [
            "waterbody_ids",
            "waterbody_outs",
        ]

        ytrue_kwargs = {}
        if train_landsurface_ytrue is not None:
            ytrue_kwargs["train_transfee_landsurface_ytrue"] = (
                train_landsurface_ytrue
            )
        if train_routing_ytrue is not None:
            ytrue_kwargs["train_transfee_routing_ytrue"] = train_routing_ytrue
        if validate_landsurface_ytrue is not None:
            ytrue_kwargs["validate_transfee_landsurface_ytrue"] = (
                validate_landsurface_ytrue
            )
        if validate_routing_ytrue is not None:
            ytrue_kwargs["validate_transfee_routing_ytrue"] = (
                validate_routing_ytrue
            )

        return super().run(
            nepochs=nepochs,
            train_transfer_x=train_transfer_x,
            train_transfee_landsurface_x=train_landsurface_x,
            train_transfee_routing_x=train_routing_x,
            train_loader_kwargs={
                k: train_details[k] for k in required_details
            },
            validate_transfer_x=validate_transfer_x,
            validate_transfee_landsurface_x=validate_landsurface_x,
            validate_transfee_routing_x=validate_routing_x,
            validate_loader_kwargs={
                k: validate_details[k]
                for k in required_details
                if validate_details is not None
            },
            **ytrue_kwargs,
            verbose=verbose,
        )

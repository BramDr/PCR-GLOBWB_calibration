from typing import Iterable

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler

from nn.IModel import IModel

from utils.sample.SequenceSampler import SequenceSampler
from utils.sample.OrderSampler import OrderSampler
from utils.sample.BatchSampler import BatchSampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.OrderLoader import OrderLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.OrderRunner import OrderRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.TransferRunner import TransferRunner
from utils.run.SurrogateRunner import SurrogateRunner

from utils.train.SequenceSuperTrainer import SequenceSuperTrainer
from utils.train.OrderTrainer import OrderTrainer

from train.utils.IModelTrainer import IModelTrainer
from train.utils.TrainFeatures import (
    derive_features,
    transfer_integrate_features,
    transfer_order_features,
    surrogate_integrate_features,
)


class OrderedTSRModelTrainer(IModelTrainer):

    def __init__(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        routing_model: IModel,
        sample_size: int,
        sequence_size: int,
        gpu_sample_size: int,
        spinup_steps: int,
        transfer_order: bool,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        loss_fn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: lr_scheduler.LRScheduler | None = None,
        gpu: int = 0,
        seed: int = 19920223,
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
            transfer_order=transfer_order,
            integrate_transfer=integrate_transfer,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            gpu=gpu,
            seed=seed,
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
            transfer_order=transfer_order,
            integrate_transfer=integrate_transfer,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            gpu=gpu,
            seed=seed,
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
        transfer_order: bool,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
        seed: int = 19920223,
    ) -> SequenceSuperTrainer:

        final_features = []
        if derive_discharge:
            final_features = [f"transfee_routing_{derive_features["storage"]}"]

        waterbody_action_surrogate = "NONE"
        if integrate_surrogate:
            waterbody_action_surrogate = "AGGREGATE"

        # Transfer
        transfer_runners = {}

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
        transfer_runners[TRANSFER_TYPES.TRANSFEE] = surrogate_runner

        # Transfer
        transfer_runner = TransferRunner(
            runners=transfer_runners,
            integrate=integrate_transfer,
            integrate_features=transfer_integrate_features,
        )

        # Batch
        batch_sampler = BatchSampler(
            batch_size=sample_size,
            shuffle=optimizer is not None,
            seed=seed,
        )
        batch_loader = BatchLoader(sampler=batch_sampler, clone=True)
        batch_runner = BatchRunner(runner=transfer_runner, loader=batch_loader)

        # GPU Batch
        gpu_batch_sampler = BatchSampler(
            batch_size=gpu_sample_size,
            shuffle=optimizer is not None,
            seed=seed,
        )
        gpu_batch_loader = BatchLoader(sampler=gpu_batch_sampler)
        gpu_batch_loader = GpuPrefetcher(loader=gpu_batch_loader, gpu=gpu)
        gpu_batch_runner = BatchRunner(
            runner=batch_runner, loader=gpu_batch_loader
        )

        # Order
        order_sampler = OrderSampler()
        order_loader = OrderLoader(sampler=order_sampler)
        order_runner = OrderRunner(
            loader=order_loader,
            runner=gpu_batch_runner,
            transfer=transfer_order,
            transfer_features=transfer_order_features,
            area_key="transfee_routing_x",
            area_feature="transfee_routing_routing_area_sum_agg",
        )
        order_trainer = OrderTrainer(
            runner=order_runner,
            loss_fn=loss_fn,
            train_feature="transfee_routing_discharge_flux",
            optimizer=optimizer,
        )

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            runner=order_runner,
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
            trainer=order_trainer,
            spinup_steps=spinup_steps,
        )

        return sequence_trainer

    def run(
        self,
        nepochs: int,
        train_transfer_x: torch.Tensor | Iterable[torch.Tensor],
        train_landsurface_x: torch.Tensor | Iterable[torch.Tensor],
        train_routing_x: torch.Tensor | Iterable[torch.Tensor],
        train_ytrue: torch.Tensor | Iterable[torch.Tensor],
        train_detailss: dict[str, Iterable[torch.Tensor]],
        validate_transfer_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_landsurface_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_routing_x: (
            torch.Tensor | Iterable[torch.Tensor] | None
        ) = None,
        validate_ytrue: torch.Tensor | Iterable[torch.Tensor] | None = None,
        validate_detailss: dict[str, Iterable[torch.Tensor]] | None = None,
        verbose: int = 0,
    ):

        required_details = [
            "samples",
            "downstream",
            "orders",
            "waterbody_ids",
            "waterbody_outs",
        ]

        return super().run(
            nepochs=nepochs,
            train_transfer_x=train_transfer_x,
            train_transfee_landsurface_x=train_landsurface_x,
            train_transfee_routing_x=train_routing_x,
            train_ytrue=train_ytrue,
            train_loader_kwargs={
                k: train_detailss[k] for k in required_details
            },
            validate_transfer_x=validate_transfer_x,
            validate_transfee_landsurface_x=validate_landsurface_x,
            validate_transfee_routing_x=validate_routing_x,
            validate_ytrue=validate_ytrue,
            validate_loader_kwargs={
                k: validate_detailss[k]
                for k in required_details
                if validate_detailss is not None
            },
            verbose=verbose,
        )

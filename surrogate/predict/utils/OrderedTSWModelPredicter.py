from typing import Iterable

import torch

from nn.IModel import IModel

from utils.sample.SequenceSampler import SequenceSampler
from utils.sample.OrderSampler import OrderSampler
from utils.sample.BatchSampler import BatchSampler
from utils.sample.WaterbodySampler import WaterbodySampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.OrderLoader import OrderLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader
from utils.load.WaterbodyLoader import WaterbodyLoader

from utils.types.WATERBODY_TYPES import WATERBODY_TYPES
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.OrderRunner import OrderRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.WaterbodyRunner import WaterbodyRunner
from utils.run.TransferRunner import TransferRunner
from utils.run.SurrogateRunner import SurrogateRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.OrderPredicter import OrderPredicter
from utils.predict.BatchPredicter import BatchPredicter
from utils.predict.WaterbodyPredicter import WaterbodyPredicter
from utils.predict.TransferPredicter import TransferPredicter
from utils.predict.SurrogatePredicter import SurrogatePredicter

from predict.utils.IModelPredicter import IModelPredicter
from predict.utils.PredictFeatures import (
    derive_features,
    surrogate_integrate_features,
    transfer_integrate_features,
    order_transfer_features,
)


class OrderedTSWModelPredicter(IModelPredicter):

    def __init__(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        river_model: IModel,
        reservoir_model: IModel,
        lake_model: IModel,
        sample_size: int,
        sequence_size: int,
        transfer_order: bool,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
    ) -> None:

        predicter = self.build_predicter(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            river_model=river_model,
            reservoir_model=reservoir_model,
            lake_model=lake_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            transfer_order=transfer_order,
            integrate_transfer=integrate_transfer,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            gpu=gpu,
        )
        predicter.register_predict_features(
            [
                "transfer_y",
                "transfee_landsurface_y",
                "transfee_landsurface_hidden",
                "transfee_landsurface_cell",
                "transfee_routing_y",
                "transfee_routing_hidden",
                "transfee_routing_cell",
            ]
        )

        super().__init__(predicter=predicter, model=transfer_model)

    def build_predicter(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        river_model: IModel,
        reservoir_model: IModel,
        lake_model: IModel,
        sample_size: int,
        sequence_size: int,
        transfer_order: bool,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
    ) -> SequencePredicter:

        final_features = []
        if derive_discharge:
            final_features = [f"transfee_routing_{derive_features["storage"]}"]

        waterbody_action_surrogate = "NONE"
        if integrate_surrogate:
            waterbody_action_surrogate = "AGGREGATE"

        # Transfer
        transfer_runners = {}
        transfer_predicters = {}

        # Transfer
        model_runner = ModuleRunner(model=transfer_model)
        model_predicter = ModulePredicter(runner=model_runner)
        transfer_runners[TRANSFER_TYPES.TRANSFER] = model_runner
        transfer_predicters[TRANSFER_TYPES.TRANSFER] = model_predicter

        # Surrogte
        surrogate_runners = {}
        surrogate_predicters = {}

        # Landsurface
        model_runner = ModuleRunner(model=landsurface_model)
        model_predicter = ModulePredicter(runner=model_runner)
        surrogate_runners[SURROGATE_TYPES.LANDSURFACE] = model_runner
        surrogate_predicters[SURROGATE_TYPES.LANDSURFACE] = model_predicter

        # Waterbody
        waterbody_runners = {}
        waterbody_predicters = {}

        # River
        model_runner = ModuleRunner(model=river_model)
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
        model_predicter = ModulePredicter(runner=model_runner)
        waterbody_runners[WATERBODY_TYPES.RIVER] = model_runner
        waterbody_predicters[WATERBODY_TYPES.RIVER] = model_predicter

        # Reservoir
        model_runner = ModuleRunner(model=reservoir_model)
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
        model_predicter = ModulePredicter(runner=model_runner)
        waterbody_runners[WATERBODY_TYPES.RESERVOIR] = model_runner
        waterbody_predicters[WATERBODY_TYPES.RESERVOIR] = model_predicter

        # Lake
        model_runner = ModuleRunner(model=lake_model)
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
        model_predicter = ModulePredicter(runner=model_runner)
        waterbody_runners[WATERBODY_TYPES.LAKE] = model_runner
        waterbody_predicters[WATERBODY_TYPES.LAKE] = model_predicter

        # Waterbody
        waterbody_sampler = WaterbodySampler()
        waterbody_loader = WaterbodyLoader(sampler=waterbody_sampler)
        waterbody_runner = WaterbodyRunner(
            runners=waterbody_runners,
            loader=waterbody_loader,
        )
        waterbody_predicter = WaterbodyPredicter(
            predicters=waterbody_predicters,
            runner=waterbody_runner,
        )
        surrogate_runners[SURROGATE_TYPES.ROUTING] = waterbody_runner
        surrogate_predicters[SURROGATE_TYPES.ROUTING] = waterbody_predicter

        # Surrogate
        surrogate_runner = SurrogateRunner(
            runners=surrogate_runners,
            integrate=integrate_surrogate,
            waterbody_action=waterbody_action_surrogate,
            integrate_features=surrogate_integrate_features,
        )
        surrogate_predicter = SurrogatePredicter(
            runner=surrogate_runner,
            predicters=surrogate_predicters,
        )
        transfer_runners[TRANSFER_TYPES.TRANSFEE] = surrogate_runner
        transfer_predicters[TRANSFER_TYPES.TRANSFEE] = surrogate_predicter

        # Transfer
        transfer_runner = TransferRunner(
            runners=transfer_runners,
            integrate=integrate_transfer,
            integrate_features=transfer_integrate_features,
        )
        transfer_predicter = TransferPredicter(
            runner=transfer_runner,
            predicters=transfer_predicters,
        )

        # Batch
        batch_sampler = BatchSampler(batch_size=sample_size)
        batch_loader = BatchLoader(sampler=batch_sampler)
        batch_loader = GpuPrefetcher(loader=batch_loader, gpu=gpu)
        batch_runner = BatchRunner(loader=batch_loader, runner=transfer_runner)
        batch_predicter = BatchPredicter(
            predicter=transfer_predicter, runner=batch_runner
        )

        # Order
        order_sampler = OrderSampler()
        order_loader = OrderLoader(sampler=order_sampler)
        order_runner = OrderRunner(
            loader=order_loader,
            runner=batch_runner,
            transfer=transfer_order,
            transfer_features=order_transfer_features,
        )
        order_predicter = OrderPredicter(
            predicter=batch_predicter, runner=order_runner
        )

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            loader=sequence_loader,
            runner=order_runner,
            state_features=[
                "transfee_landsurface_hidden",
                "transfee_landsurface_cell",
                "transfee_routing_hidden",
                "transfee_routing_cell",
            ],
            final_features=final_features,
        )
        sequence_predicter = SequencePredicter(
            predicter=order_predicter, runner=sequence_runner
        )

        return sequence_predicter

    def run(
        self,
        transfer_x: torch.Tensor | Iterable[torch.Tensor],
        landsurface_x: torch.Tensor | Iterable[torch.Tensor],
        routing_x: torch.Tensor | Iterable[torch.Tensor],
        samples: torch.Tensor,
        waterbody_ids: torch.Tensor,
        waterbody_outs: torch.Tensor,
        waterbody_types: torch.Tensor,
        downstream: torch.Tensor,
        orders: torch.Tensor,
        verbose: int = 0,
    ) -> None:
        ys = super().run(
            verbose=verbose,
            transfer_x=transfer_x,
            transfee_landsurface_x=landsurface_x,
            transfee_routing_x=routing_x,
            loader_kwargs={
                "samples": samples,
                "waterbody_ids": waterbody_ids,
                "waterbody_outs": waterbody_outs,
                "waterbody_types": waterbody_types,
                "orders": orders,
                "downstream": downstream,
            },
        )
        ys["landsurface_y"] = ys.pop("transfee_landsurface_y")
        ys["landsurface_hidden"] = ys.pop("transfee_landsurface_hidden")
        ys["landsurface_cell"] = ys.pop("transfee_landsurface_cell")
        ys["routing_y"] = ys.pop("transfee_routing_y")
        ys["routing_hidden"] = ys.pop("transfee_routing_hidden")
        ys["routing_cell"] = ys.pop("transfee_routing_cell")
        return ys

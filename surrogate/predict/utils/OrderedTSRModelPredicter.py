from typing import Iterable

import torch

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
from utils.run.SurrogateRunner import SurrogateRunner
from utils.run.TransferRunner import TransferRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.OrderPredicter import OrderPredicter
from utils.predict.BatchPredicter import BatchPredicter
from utils.predict.SurrogatePredicter import SurrogatePredicter
from utils.predict.TransferPredicter import TransferPredicter

from predict.utils.IModelPredicter import IModelPredicter
from predict.utils.PredictFeatures import (
    derive_features,
    transfer_integrate_features,
    surrogate_integrate_features,
    transfer_routing_order_features,
)


class OrderedTSRModelPredicter(IModelPredicter):

    def __init__(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        routing_model: IModel,
        sample_size: int,
        sequence_size: int,
        transfer_order: bool,
        integrate_transfer: bool,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
    ):

        predicter = self.build_predicter(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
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

        super().__init__(predicter=predicter, model=landsurface_model)

    def build_predicter(
        self,
        transfer_model: IModel,
        landsurface_model: IModel,
        routing_model: IModel,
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
        model_predicter = ModulePredicter(runner=model_runner)
        surrogate_runners[SURROGATE_TYPES.ROUTING] = model_runner
        surrogate_predicters[SURROGATE_TYPES.ROUTING] = model_predicter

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
            transfer_features=transfer_routing_order_features,
            area_key="routing_x",
            area_feature="routing_routing_area_sum_agg",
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
                "landsurface_hidden",
                "landsurface_cell",
                "routing_hidden",
                "routing_cell",
            ],
            final_features=final_features,
        )
        sequence_predicter = SequencePredicter(
            predicter=order_predicter, runner=sequence_runner
        )

        return sequence_predicter

    def run(
        self,
        landsurface_xs: torch.Tensor | Iterable[torch.Tensor],
        routing_xs: torch.Tensor | Iterable[torch.Tensor],
        detailss: dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]],
        verbose: int = 0,
    ):

        required_details = [
            "samples",
            "orders",
            "downstream",
            "waterbody_ids",
            "waterbody_outs",
        ]

        return super().run(
            verbose=verbose,
            landsurface_x=landsurface_xs,
            routing_x=routing_xs,
            loader_kwargs={k: detailss[k] for k in required_details},
        )

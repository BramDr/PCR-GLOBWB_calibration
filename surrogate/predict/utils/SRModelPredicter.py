from typing import Iterable

import torch

from nn.IModel import IModel

from utils.sample.SequenceSampler import SequenceSampler
from utils.sample.BatchSampler import BatchSampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.types.SURROGATE_TYPES import SURROGATE_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.SurrogateRunner import SurrogateRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.BatchPredicter import BatchPredicter
from utils.predict.SurrogatePredicter import SurrogatePredicter

from predict.utils.IModelPredicter import IModelPredicter
from predict.utils.PredictFeatures import (
    derive_features,
    surrogate_integrate_features,
)


class SRModelPredicter(IModelPredicter):

    def __init__(
        self,
        landsurface_model: IModel,
        routing_model: IModel,
        sample_size: int,
        sequence_size: int,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
    ):

        predicter = self.build_predicter(
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            integrate_surrogate=integrate_surrogate,
            derive_discharge=derive_discharge,
            gpu=gpu,
        )
        predicter.register_predict_features(
            [
                "landsurface_y",
                "landsurface_hidden",
                "landsurface_cell",
                "routing_y",
                "routing_hidden",
                "routing_cell",
            ]
        )

        super().__init__(predicter=predicter, model=landsurface_model)

    def build_predicter(
        self,
        landsurface_model: IModel,
        routing_model: IModel,
        sample_size: int,
        sequence_size: int,
        integrate_surrogate: bool,
        derive_discharge: bool,
        gpu: int = 0,
    ) -> SequencePredicter:

        final_features = []
        if derive_discharge:
            final_features = [f"routing_{derive_features["storage"]}"]

        waterbody_action_surrogate = "NONE"
        if integrate_surrogate:
            waterbody_action_surrogate = "IGNORE"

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

        # Batch
        batch_sampler = BatchSampler(batch_size=sample_size)
        batch_loader = BatchLoader(sampler=batch_sampler)
        batch_loader = GpuPrefetcher(loader=batch_loader, gpu=gpu)
        batch_runner = BatchRunner(
            loader=batch_loader, runner=surrogate_runner
        )
        batch_predicter = BatchPredicter(
            predicter=surrogate_predicter, runner=batch_runner
        )

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            loader=sequence_loader,
            runner=batch_runner,
            state_features=[
                "landsurface_hidden",
                "landsurface_cell",
                "routing_hidden",
                "routing_cell",
            ],
            final_features=final_features,
        )
        sequence_predicter = SequencePredicter(
            predicter=batch_predicter, runner=sequence_runner
        )

        return sequence_predicter

    def run(
        self,
        landsurface_x: torch.Tensor | Iterable[torch.Tensor],
        routing_x: torch.Tensor | Iterable[torch.Tensor],
        details: dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]],
        verbose: int = 0,
    ):

        required_details = [
            "waterbody_ids",
            "waterbody_outs",
        ]

        return super().run(
            verbose=verbose,
            landsurface_x=landsurface_x,
            routing_x=routing_x,
            loader_kwargs={k: details[k] for k in required_details},
        )

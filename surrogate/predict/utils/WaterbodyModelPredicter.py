from typing import Iterable

import torch

from nn.IModel import IModel

from utils.sample.SequenceSampler import SequenceSampler
from utils.sample.BatchSampler import BatchSampler
from utils.sample.WaterbodySampler import WaterbodySampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader
from utils.load.WaterbodyLoader import WaterbodyLoader

from utils.types.WATERBODY_TYPES import WATERBODY_TYPES

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner
from utils.run.WaterbodyRunner import WaterbodyRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.BatchPredicter import BatchPredicter
from utils.predict.WaterbodyPredicter import WaterbodyPredicter

from predict.utils.IModelPredicter import IModelPredicter

derive_features = {
    "input": {
        "influx": ["upstream_discharge_flux", "runoff_flux"],
        "outflux": ["surface_abstraction_flux"],
    },
    "output": {"influx": [], "outflux": ["surface_evaporation_flux"]},
    "storage": "surface_storage_flux",
    "derive": "discharge_flux",
}


class WaterbodyModelPredicter(IModelPredicter):

    def __init__(
        self,
        river_model: IModel,
        reservoir_model: IModel,
        lake_model: IModel,
        sample_size: int,
        sequence_size: int,
        derive: bool,
        gpu: int = 0,
    ) -> None:

        predicter = self.build_predicter(
            river_model=river_model,
            reservoir_model=reservoir_model,
            lake_model=lake_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            derive=derive,
            gpu=gpu,
        )
        predicter.register_predict_features(
            [
                "y",
                "hidden",
                "cell",
            ]
        )

        super().__init__(predicter=predicter, model=river_model)

    def build_predicter(
        self,
        river_model: IModel,
        reservoir_model: IModel,
        lake_model: IModel,
        sample_size: int,
        sequence_size: int,
        derive: bool,
        gpu: int = 0,
    ) -> SequencePredicter:

        final_features = []
        if derive:
            final_features = [derive_features["storage"]]

        # Waterbody
        waterbody_runners = {}
        waterbody_predicters = {}

        # River
        model_runner = ModuleRunner(model=river_model)
        if derive:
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
        if derive:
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
        if derive:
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

        # Batch
        batch_sampler = BatchSampler(batch_size=sample_size)
        batch_loader = BatchLoader(sampler=batch_sampler)
        batch_loader = GpuPrefetcher(loader=batch_loader, gpu=gpu)
        batch_runner = BatchRunner(
            loader=batch_loader, runner=waterbody_runner
        )
        batch_predicter = BatchPredicter(
            predicter=waterbody_predicter, runner=batch_runner
        )

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            loader=sequence_loader,
            runner=batch_runner,
            state_features=["hidden", "cell"],
            final_features=final_features,
        )
        sequence_predicter = SequencePredicter(
            predicter=batch_predicter, runner=sequence_runner
        )

        return sequence_predicter

    def run(
        self,
        x: torch.Tensor | Iterable[torch.Tensor],
        waterbody_types: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        verbose: int = 0,
    ) -> None:
        kwargs = {"x": x}
        if hidden is not None:
            kwargs["hidden"] = hidden
        if cell is not None:
            kwargs["cell"] = cell
        ys = super().run(
            **kwargs,
            verbose=verbose,
            loader_kwargs={"waterbody_types": waterbody_types},
        )
        return ys

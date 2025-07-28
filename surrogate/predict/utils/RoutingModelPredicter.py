from typing import Iterable

import torch

from nn.IModel import IModel

from utils.sample.BatchSampler import BatchSampler
from utils.sample.SequenceSampler import SequenceSampler

from utils.load.SequenceLoader import SequenceLoader
from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.run.ModuleRunner import ModuleRunner
from utils.run.DerivedRunner import DerivedRunner
from utils.run.SequenceRunner import SequenceRunner
from utils.run.BatchRunner import BatchRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.BatchPredicter import BatchPredicter
from predict.utils.IModelPredicter import IModelPredicter

derive_features = {
    "input": {
        "influx": ["upstream_discharge_flux", "runoff_flux"],
        "outflux": ["surface_abstraction_flux"],
    },
    "output": {"influx": [], "outflux": []},
    "storage": "surface_storage_flux",
    "derive": "discharge_flux",
}


class RoutingModelPredicter(IModelPredicter):

    def __init__(
        self,
        model: IModel,
        sample_size: int,
        sequence_size: int,
        derive: bool,
        gpu: int = 0,
    ) -> None:

        predicter = self.build_predicter(
            model=model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            derive=derive,
            gpu=gpu,
        )
        predicter.register_predict_features(features=["y", "hidden", "cell"])

        super().__init__(
            predicter=predicter,
            model=model,
        )

    def build_predicter(
        self,
        model: IModel,
        sample_size: int,
        sequence_size: int,
        derive: bool,
        gpu: int = 0,
    ) -> SequencePredicter:

        final_features = []
        if derive:
            final_features = [derive_features["storage"]]

        model_runner = ModuleRunner(model=model)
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

        batch_sampler = BatchSampler(batch_size=sample_size)
        batch_loader = BatchLoader(sampler=batch_sampler)
        batch_runner = BatchRunner(loader=batch_loader, runner=model_runner)
        batch_predicter = BatchPredicter(
            predicter=model_predicter, runner=batch_runner
        )

        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_loader = GpuPrefetcher(loader=sequence_loader, gpu=gpu)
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
        hidden: torch.Tensor | Iterable[torch.Tensor] | None = None,
        cell: torch.Tensor | Iterable[torch.Tensor] | None = None,
        verbose: int = 1,
    ) -> None:
        kwargs = {"x": x}
        if hidden is not None:
            kwargs["hidden"] = hidden
        if cell is not None:
            kwargs["cell"] = cell
        return super().run(
            **kwargs,
            verbose=verbose,
        )

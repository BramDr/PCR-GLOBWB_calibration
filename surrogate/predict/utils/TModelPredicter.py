from typing import Iterable
import warnings

import torch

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

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.SequencePredicter import SequencePredicter
from utils.predict.BatchPredicter import BatchPredicter
from utils.predict.TransferPredicter import TransferPredicter

from predict.utils.IModelPredicter import IModelPredicter
from predict.utils.PredictFeatures import (
    transfer_landsurface_integrate_features,
)


class TModelPredicter(IModelPredicter):

    def __init__(
        self,
        transfer_model: IModel,
        transfee_model: IModel,
        sample_size: int,
        sequence_size: int,
        integrate_transfer: bool,
        gpu: int = 0,
    ):

        predicter = self.build_predicter(
            transfer_model=transfer_model,
            transfee_model=transfee_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            integrate_transfer=integrate_transfer,
            gpu=gpu,
        )
        predicter.register_predict_features(
            [
                "transfer_y",
                "transfee_y",
                "transfee_hidden",
                "transfee_cell",
            ]
        )

        super().__init__(predicter=predicter, model=transfee_model)

    def build_predicter(
        self,
        transfer_model: IModel,
        transfee_model: IModel,
        sample_size: int,
        sequence_size: int,
        integrate_transfer: bool,
        gpu: int = 0,
    ) -> SequencePredicter:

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
        transfer_predicters = {}

        # Transfer
        model_runner = ModuleRunner(model=transfer_model)
        model_predicter = ModulePredicter(runner=model_runner)
        transfer_runners[TRANSFER_TYPES.TRANSFER] = model_runner
        transfer_predicters[TRANSFER_TYPES.TRANSFER] = model_predicter

        # Transfee
        model_runner = ModuleRunner(model=transfee_model)
        model_predicter = ModulePredicter(runner=model_runner)
        transfer_runners[TRANSFER_TYPES.TRANSFEE] = model_runner
        transfer_predicters[TRANSFER_TYPES.TRANSFEE] = model_predicter

        # Transfer
        transfer_runner = TransferRunner(
            runners=transfer_runners,
            integrate=integrate_transfer,
            integrate_features=transfer_landsurface_integrate_features,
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

        # Sequence
        sequence_sampler = SequenceSampler(sequence_size=sequence_size)
        sequence_loader = SequenceLoader(sampler=sequence_sampler)
        sequence_runner = SequenceRunner(
            loader=sequence_loader,
            runner=batch_runner,
            state_features=[
                "transfee_hidden",
                "transfee_cell",
            ],
        )
        sequence_predicter = SequencePredicter(
            predicter=batch_predicter, runner=sequence_runner
        )

        return sequence_predicter

    def run(
        self,
        transfer_x: torch.Tensor | Iterable[torch.Tensor],
        transfee_x: torch.Tensor | Iterable[torch.Tensor],
        details: dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]],
        verbose: int = 0,
    ):

        required_details = [
            "waterbody_ids",
            "waterbody_outs",
        ]

        return super().run(
            verbose=verbose,
            transfer_x=transfer_x,
            transfee_x=transfee_x,
            loader_kwargs={k: details[k] for k in required_details},
        )

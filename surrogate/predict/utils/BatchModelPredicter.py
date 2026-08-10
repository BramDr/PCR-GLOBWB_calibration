from typing import Iterable

import torch

from nn.IModel import IModel

from utils.sample.BatchSampler import BatchSampler

from utils.load.GpuPrefetcher import GpuPrefetcher
from utils.load.BatchLoader import BatchLoader

from utils.run.ModuleRunner import ModuleRunner
from utils.run.BatchRunner import BatchRunner

from utils.predict.ModulePredicter import ModulePredicter
from utils.predict.BatchPredicter import BatchPredicter
from predict.utils.IModelPredicter import IModelPredicter


class BatchModelPredicter(IModelPredicter):

    def __init__(self, model: IModel, sample_size: int, gpu: int = 0):

        predicter = self.build_predicter(
            model=model, sample_size=sample_size, gpu=gpu
        )
        predicter.register_predict_features(features=["y"])

        super().__init__(
            predicter=predicter,
            model=model,
        )

    def build_predicter(
        self, model: IModel, sample_size: int, gpu: int = 0
    ) -> BatchPredicter:

        model_runner = ModuleRunner(model=model)
        model_predicter = ModulePredicter(runner=model_runner)

        batch_sampler = BatchSampler(batch_size=sample_size)
        batch_loader = BatchLoader(sampler=batch_sampler)
        if gpu >= 0:
            batch_loader = GpuPrefetcher(loader=batch_loader, gpu=gpu)
        batch_runner = BatchRunner(loader=batch_loader, runner=model_runner)
        batch_predicter = BatchPredicter(
            predicter=model_predicter, runner=batch_runner
        )

        return batch_predicter

    def run(
        self,
        x: torch.Tensor | Iterable[torch.Tensor],
        verbose: int = 1,
    ):
        return super().run(x=x, verbose=verbose)

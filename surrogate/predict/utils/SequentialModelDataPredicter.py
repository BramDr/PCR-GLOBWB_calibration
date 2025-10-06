import pathlib as pl

import torch

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from predict.utils.SequentialModelPredicter import SequentialModelPredicter


class SequentialModelDataPredicter(SequentialModelPredicter):

    def run(
        self,
        x_features: list[str],
        x_transformers: list[Transformer],
        x_directory: pl.Path,
        stations: list[str] | None = None,
        hidden: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        recusive: bool = True,
        verbose: int = 0,
    ) -> None:

        data_loader = DirectoryDataLoader(
            directories=[x_directory],
            features=x_features,
            names=stations,
            recusive=recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        x = tensor_loader

        return super().run(
            x=x,
            hidden=hidden,
            cell=cell,
            verbose=verbose,
        )

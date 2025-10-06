from typing import Iterable
import pathlib as pl

import torch

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from nn.functional.Transformer import Transformer

from train.utils.BatchModelTrainer import BatchModelTrainer


class BatchModelDataTrainer(BatchModelTrainer):

    def run(
        self,
        nepochs: int,
        x_features: list[str],
        ytrue_features: list[str],
        x_transformers: list[Transformer],
        ytrue_transformers: list[Transformer],
        train_x: pl.Path | Iterable[pl.Path],
        train_ytrue: pl.Path | Iterable[pl.Path],
        train_stations: list[str],
        validate_x: pl.Path | Iterable[pl.Path] | None = None,
        validate_ytrue: pl.Path | Iterable[pl.Path] | None = None,
        validate_stations: list[str] | None = None,
        verbose: int = 0,
    ) -> None:

        if isinstance(train_x, pl.Path):
            train_x = [train_x]
        if isinstance(train_ytrue, pl.Path):
            train_ytrue = [train_ytrue]
        if validate_x is not None:
            if isinstance(validate_x, pl.Path):
                validate_x = [validate_x]
        if validate_ytrue is not None:
            if isinstance(validate_ytrue, pl.Path):
                validate_ytrue = [validate_ytrue]

        data_loader = DirectoryDataLoader(
            directories=train_x,
            features=x_features,
            names=train_stations,
            shuffle=True,
            recursive=False,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=x_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=train_ytrue,
            features=ytrue_features,
            names=train_stations,
            shuffle=True,
            recursive=False,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=ytrue_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_ytrue = tensor_loader

        if validate_x is not None:
            data_loader = DirectoryDataLoader(
                directories=validate_x,
                features=x_features,
                names=validate_stations,
                shuffle=False,
                recursive=False,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=x_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_x = tensor_loader

        if validate_ytrue is not None:
            data_loader = DirectoryDataLoader(
                directories=validate_ytrue,
                features=ytrue_features,
                names=validate_stations,
                shuffle=False,
                recursive=False,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=ytrue_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_ytrue = tensor_loader

        return super().run(
            nepochs=nepochs,
            train_x=train_x,
            train_ytrue=train_ytrue,
            validate_x=validate_x,
            validate_ytrue=validate_ytrue,
            verbose=verbose,
        )

import pathlib as pl

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from train.utils.SequentialModelTrainer import SequentialModelTrainer


class SequentialModelDataTrainer(SequentialModelTrainer):

    def run(
        self,
        nepochs: int,
        x_features: list[str],
        ytrue_features: list[str],
        x_transformers: list[Transformer],
        y_transformers: list[Transformer],
        train_x_directories: list[pl.Path],
        train_ytrue_directories: list[pl.Path],
        train_stations: list[str] | None = None,
        validate_x_directories: list[pl.Path] | None = None,
        validate_ytrue_directories: list[pl.Path] | None = None,
        validate_stations: list[str] | None = None,
        recursive: bool = False,
        verbose: int = 0,
    ) -> None:

        data_loader = DirectoryDataLoader(
            directories=train_x_directories,
            features=x_features,
            names=train_stations,
            shuffle=True,
            recursive=recursive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=train_ytrue_directories,
            features=ytrue_features,
            names=train_stations,
            shuffle=True,
            recursive=recursive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=y_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_ytrue = tensor_loader

        validate_x = None
        validate_ytrue = None
        if (
            validate_x_directories is not None
            and validate_ytrue_directories is not None
        ):
            data_loader = DirectoryDataLoader(
                directories=validate_x_directories,
                features=x_features,
                names=validate_stations,
                shuffle=False,
                recursive=recursive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=x_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_x = tensor_loader

            data_loader = DirectoryDataLoader(
                directories=validate_ytrue_directories,
                features=ytrue_features,
                names=validate_stations,
                shuffle=False,
                recursive=recursive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=y_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_ytrue = tensor_loader

        return super().run(
            nepochs=nepochs,
            train_x=train_x,
            train_ytrue=train_ytrue,
            validate_x=validate_x,
            validate_ytrue=validate_ytrue,
            verbose=verbose,
        )

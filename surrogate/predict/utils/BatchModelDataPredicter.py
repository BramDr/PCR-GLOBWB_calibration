import pathlib as pl

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from predict.utils.BatchModelPredicter import BatchModelPredicter


class BatchModelDataPredicter(BatchModelPredicter):

    def run(
        self,
        x_features: list[str],
        x_transformers: list[Transformer],
        x: pl.Path | list[pl.Path],
        stations: list[str] | None = None,
        recursive: bool = False,
        verbose: int = 0,
    ) -> None:

        if isinstance(x, pl.Path):
            x = [x]

        data_loader = DirectoryDataLoader(
            directories=x,
            features=x_features,
            names=stations,
            recursive=recursive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        x = tensor_loader

        return super().run(
            x=x,
            verbose=verbose,
        )

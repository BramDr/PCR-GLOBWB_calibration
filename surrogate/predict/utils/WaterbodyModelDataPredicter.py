import pathlib as pl

import torch

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.WaterbodyDataLoader import WaterbodyDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from utils.types.WATERBODY_TYPES import WATERBODY_TYPES

from predict.utils.WaterbodyModelPredicter import WaterbodyModelPredicter


class WaterbodyModelDataPredicter(WaterbodyModelPredicter):

    def run(
        self,
        x_features: list[str],
        x_transformers: dict[WATERBODY_TYPES, list[Transformer]],
        x_directory: pl.Path,
        waterbody_types: torch.Tensor,
        hidden: torch.Tensor | None = None,
        cell: torch.Tensor | None = None,
        stations: list[str] | None = None,
        recursive: bool = False,
        verbose: int = 0,
    ) -> None:

        data_loader = DirectoryDataLoader(
            directories=[x_directory],
            features=x_features,
            names=stations,
            recursive=recursive,
        )
        tensor_loader = WaterbodyDataLoader(
            data_loader=data_loader,
            transformers=x_transformers,
            waterbody_types=waterbody_types,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        x = tensor_loader

        return super().run(
            x=x,
            hidden=hidden,
            cell=cell,
            waterbody_types=waterbody_types,
            verbose=verbose,
        )

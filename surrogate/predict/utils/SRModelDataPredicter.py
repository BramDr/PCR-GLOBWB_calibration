import pathlib as pl

import torch

from utils.load_data.ListDataLoader import ListDataLoader
from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from predict.utils.SRModelPredicter import SRModelPredicter


class SRModelDataPredicter(SRModelPredicter):

    def run(
        self,
        landsurface_x_features: list[str],
        landsurface_x_transformers: list[Transformer],
        landsurface_x_directory: pl.Path,
        routing_x_features: list[str],
        routing_x_transformers: list[Transformer],
        routing_x_directory: pl.Path,
        details: dict[str, torch.Tensor],
        samples_slices: list[slice] | None = None,
        landsurface_recusive: bool = True,
        routing_recusive: bool = True,
        verbose: int = 0,
    ) -> None:

        if samples_slices is not None:
            details = {
                k: ListDataLoader(list=[v[s] for s in samples_slices])
                for k, v in details.items()
            }

        data_loader = DirectoryDataLoader(
            directories=[landsurface_x_directory],
            features=landsurface_x_features,
            samples_slices=samples_slices,
            recursive=landsurface_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        landsurface_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[routing_x_directory],
            features=routing_x_features,
            samples_slices=samples_slices,
            recursive=routing_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        routing_x = tensor_loader

        return super().run(
            verbose=verbose,
            landsurface_x=landsurface_x,
            routing_x=routing_x,
            details=details,
        )

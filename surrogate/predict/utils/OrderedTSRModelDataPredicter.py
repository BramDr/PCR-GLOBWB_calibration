import pathlib as pl

import torch

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from predict.utils.OrderedTSRModelPredicter import OrderedTSRModelPredicter


class OrderedTSRModelDataPredicter(OrderedTSRModelPredicter):

    def run(
        self,
        transfer_x_features: list[str],
        transfer_x_transformers: list[Transformer],
        transfer_x_directory: pl.Path,
        landsurface_x_features: list[str],
        landsurface_x_transformers: list[Transformer],
        landsurface_x_directory: pl.Path,
        routing_x_features: list[str],
        routing_x_transformers: list[Transformer],
        routing_x_directory: pl.Path,
        samples: torch.Tensor,
        waterbody_ids: torch.Tensor,
        waterbody_outs: torch.Tensor,
        downstream: torch.Tensor,
        orders: torch.Tensor,
        stations: list[str] | None = None,
        transfer_recusive: bool = False,
        landsurface_recusive: bool = True,
        routing_recusive: bool = True,
        verbose: int = 0,
    ) -> None:

        data_loader = DirectoryDataLoader(
            directories=[transfer_x_directory],
            features=transfer_x_features,
            names=stations,
            recursive=transfer_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=transfer_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        transfer_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[landsurface_x_directory],
            features=landsurface_x_features,
            names=stations,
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
            names=stations,
            recursive=routing_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        routing_x = tensor_loader

        return super().run(
            transfer_x=transfer_x,
            landsurface_x=landsurface_x,
            routing_x=routing_x,
            samples=samples,
            waterbody_ids=waterbody_ids,
            waterbody_outs=waterbody_outs,
            downstream=downstream,
            orders=orders,
            verbose=verbose,
        )

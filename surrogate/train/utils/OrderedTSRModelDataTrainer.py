import pathlib as pl

import torch

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.Transformer import Transformer

from train.utils.OrderedTSRModelTrainer import OrderedTSRModelTrainer


class OrderedTSRModelDataTrainer(OrderedTSRModelTrainer):

    def run(
        self,
        nepochs: int,
        transfer_x_features: list[str],
        landsurface_x_features: list[str],
        routing_x_features: list[str],
        ytrue_features: list[str],
        transfer_x_transformers: list[Transformer],
        landsurface_x_transformers: list[Transformer],
        routing_x_transformers: list[Transformer],
        ytrue_transformers: list[str],
        train_transfer_x_directories: list[pl.Path],
        train_landsurface_x_directories: list[pl.Path],
        train_routing_x_directories: list[pl.Path],
        train_ytrue_directories: list[pl.Path],
        train_stations: list[str],
        train_detailss: dict[str, torch.Tensor],
        validate_transfer_x_directories: list[pl.Path] | None = None,
        validate_landsurface_x_directories: list[pl.Path] | None = None,
        validate_routing_x_directories: list[pl.Path] | None = None,
        validate_ytrue_directories: list[pl.Path] | None = None,
        validate_stations: list[str] | None = None,
        validate_detailss: dict[str, torch.Tensor] | None = None,
        verbose: int = 0,
    ) -> None:

        train_slices = []
        for orders in train_detailss["orders"].values():
            max_order = torch.max(orders)
            max_selection = orders == max_order
            max_index = torch.where(max_selection)[0]
            assert len(max_index) == 1
            max_index = max_index.item()
            max_slice = slice(max_index, max_index + 1)
            train_slices.append(max_slice)

        data_loader = DirectoryDataLoader(
            directories=[train_transfer_x_directories],
            features=transfer_x_features,
            names=train_stations,
            shuffle=True,
            recursive=False,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=transfer_x_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_transfer_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_landsurface_x_directories],
            features=landsurface_x_features,
            names=train_stations,
            shuffle=True,
            recursive=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_x_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_landsurface_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_routing_x_directories],
            features=routing_x_features,
            names=train_stations,
            shuffle=True,
            recursive=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_x_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_routing_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_ytrue_directories],
            features=ytrue_features,
            names=train_stations,
            shuffle=True,
            recursive=True,
            samples_slices=train_slices,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=ytrue_transformers,
        )
        # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_ytrue = tensor_loader

        validate_slices = None
        if validate_detailss is not None:
            validate_slices = []
            for orders in validate_detailss["orders"].values():
                max_order = torch.max(orders)
                max_selection = orders == max_order
                max_index = torch.where(max_selection)[0]
                assert len(max_index) == 1
                max_index = max_index.item()
                max_slice = slice(max_index, max_index + 1)
                validate_slices.append(max_slice)

        validate_transfer_x = None
        if validate_transfer_x_directories is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_transfer_x_directories],
                features=transfer_x_features,
                names=validate_stations,
                shuffle=False,
                recursive=False,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=transfer_x_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_transfer_x = tensor_loader

        validate_landsurface_x = None
        if validate_landsurface_x_directories is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_landsurface_x_directories],
                features=landsurface_x_features,
                names=validate_stations,
                shuffle=False,
                recursive=True,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=landsurface_x_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_landsurface_x = tensor_loader

        validate_routing_x = None
        if validate_routing_x_directories is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_routing_x_directories],
                features=routing_x_features,
                names=validate_stations,
                shuffle=False,
                recursive=True,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=routing_x_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_routing_x = tensor_loader

        validate_ytrue = None
        if validate_ytrue_directories is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_ytrue_directories],
                features=ytrue_features,
                names=validate_stations,
                shuffle=False,
                recursive=True,
                samples_slices=validate_slices,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=ytrue_transformers,
            )
            # tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_ytrue = tensor_loader

        return super().run(
            nepochs=nepochs,
            train_transfer_x=train_transfer_x,
            train_landsurface_x=train_landsurface_x,
            train_routing_x=train_routing_x,
            train_ytrue=train_ytrue,
            train_detailss=train_detailss,
            validate_transfer_x=validate_transfer_x,
            validate_landsurface_x=validate_landsurface_x,
            validate_routing_x=validate_routing_x,
            validate_ytrue=validate_ytrue,
            validate_detailss=validate_detailss,
            verbose=verbose,
        )

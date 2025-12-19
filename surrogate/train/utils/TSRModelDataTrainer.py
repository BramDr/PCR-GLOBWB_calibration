import pathlib as pl

import torch

from utils.load_data.ListDataLoader import ListDataLoader
from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher
from nn.functional.ITransformer import ITransformer

from train.utils.TSRModelTrainer import TSRModelTrainer


class TSRModelDataTrainer(TSRModelTrainer):

    def run(
        self,
        nepochs: int,
        transfer_x_features: list[str],
        transfer_x_transformers: list[ITransformer],
        landsurface_x_features: list[str],
        landsurface_x_transformers: list[ITransformer],
        landsurface_ytrue_features: list[str],
        landsurface_ytrue_transformers: list[ITransformer],
        routing_x_features: list[str],
        routing_x_transformers: list[ITransformer],
        routing_ytrue_features: list[str],
        routing_ytrue_transformers: list[ITransformer],
        train_transfer_x_directory: pl.Path,
        train_landsurface_x_directory: pl.Path,
        train_landsurface_ytrue_directory: pl.Path,
        train_routing_x_directory: pl.Path,
        train_routing_ytrue_directory: pl.Path,
        train_details: dict[str, torch.Tensor],
        train_samples_slices: list[slice] | None = None,
        validate_transfer_x_directory: pl.Path | None = None,
        validate_landsurface_x_directory: pl.Path | None = None,
        validate_landsurface_ytrue_directory: pl.Path | None = None,
        validate_routing_x_directory: pl.Path | None = None,
        validate_routing_ytrue_directory: pl.Path | None = None,
        validate_details: dict[str, torch.Tensor] | None = None,
        validate_samples_slices: list[slice] | None = None,
        transfer_recusive: bool = False,
        landsurface_recusive: bool = True,
        routing_recusive: bool = True,
        verbose: int = 0,
    ):

        if train_samples_slices is not None:
            train_details = {
                k: ListDataLoader(
                    list=[v[s] for s in train_samples_slices],
                    shuffle=True,
                )
                for k, v in train_details.items()
            }
            train_details = {
                k: ThreadPrefetcher(loader=v) for k, v in train_details.items()
            }

        data_loader = DirectoryDataLoader(
            directories=[train_transfer_x_directory],
            features=transfer_x_features,
            samples_slices=train_samples_slices,
            recursive=transfer_recusive,
            shuffle=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=transfer_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_transfer_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_landsurface_x_directory],
            features=landsurface_x_features,
            samples_slices=train_samples_slices,
            recursive=landsurface_recusive,
            shuffle=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_landsurface_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_routing_x_directory],
            features=routing_x_features,
            samples_slices=train_samples_slices,
            recursive=routing_recusive,
            shuffle=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_routing_x = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_landsurface_ytrue_directory],
            features=landsurface_ytrue_features,
            samples_slices=train_samples_slices,
            recursive=landsurface_recusive,
            shuffle=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_ytrue_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_landsurface_ytrue = tensor_loader

        data_loader = DirectoryDataLoader(
            directories=[train_routing_ytrue_directory],
            features=routing_ytrue_features,
            samples_slices=train_samples_slices,
            recursive=routing_recusive,
            shuffle=True,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_ytrue_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        train_routing_ytrue = tensor_loader

        if validate_details is not None:
            if validate_samples_slices is not None:
                validate_details = {
                    k: ListDataLoader(
                        list=[v[s] for s in validate_samples_slices]
                    )
                    for k, v in validate_details.items()
                }
                validate_details = {
                    k: ThreadPrefetcher(loader=v)
                    for k, v in validate_details.items()
                }

        validate_transfer_x = None
        validate_landsurface_x = None
        validate_routing_x = None
        validate_landsurface_ytrue = None
        validate_routing_ytrue = None
        if validate_transfer_x_directory is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_transfer_x_directory],
                features=transfer_x_features,
                samples_slices=validate_samples_slices,
                recursive=transfer_recusive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=transfer_x_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_transfer_x = tensor_loader

        if validate_landsurface_x_directory is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_landsurface_x_directory],
                features=landsurface_x_features,
                samples_slices=validate_samples_slices,
                recursive=landsurface_recusive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=landsurface_x_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_landsurface_x = tensor_loader

        if validate_routing_x_directory is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_routing_x_directory],
                features=routing_x_features,
                samples_slices=validate_samples_slices,
                recursive=routing_recusive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=routing_x_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_routing_x = tensor_loader

        if validate_landsurface_ytrue_directory is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_landsurface_ytrue_directory],
                features=landsurface_ytrue_features,
                samples_slices=validate_samples_slices,
                recursive=landsurface_recusive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=landsurface_ytrue_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_landsurface_ytrue = tensor_loader

        if validate_routing_ytrue_directory is not None:
            data_loader = DirectoryDataLoader(
                directories=[validate_routing_ytrue_directory],
                features=routing_ytrue_features,
                samples_slices=validate_samples_slices,
                recursive=routing_recusive,
            )
            tensor_loader = TensorDataLoader(
                data_loader=data_loader,
                transformers=routing_ytrue_transformers,
            )
            tensor_loader = ThreadPrefetcher(loader=tensor_loader)
            validate_routing_ytrue = tensor_loader

        return super().run(
            nepochs=nepochs,
            verbose=verbose,
            train_transfer_x=train_transfer_x,
            train_landsurface_x=train_landsurface_x,
            train_landsurface_ytrue=train_landsurface_ytrue,
            train_routing_x=train_routing_x,
            train_routing_ytrue=train_routing_ytrue,
            train_details=train_details,
            validate_transfer_x=validate_transfer_x,
            validate_landsurface_x=validate_landsurface_x,
            validate_landsurface_ytrue=validate_landsurface_ytrue,
            validate_routing_x=validate_routing_x,
            validate_routing_ytrue=validate_routing_ytrue,
            validate_details=validate_details,
        )

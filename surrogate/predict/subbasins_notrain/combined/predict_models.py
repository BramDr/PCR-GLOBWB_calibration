import pathlib as pl

import torch
import numpy as np
import pandas as pd

from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.OrderedModelDataPredicter import OrderedModelDataPredicter


prepare_dir = pl.Path("../../../prepare/subbasins/saves")
transfer_setup_dir = pl.Path(
    "../../../setup/subbasins/transfer/saves_developset"
)
landsurface_setup_dir = pl.Path(
    "../../../setup/subbasins/landsurface/saves_developset"
)
routing_setup_dir = pl.Path(
    "../../../setup/subbasins/routing/saves_developset"
)
transfer_train_dir = pl.Path("../../../train/transfer/saves")
landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
routing_train_dir = pl.Path("../../../train/routing/saves")
transfer_out_dir = pl.Path("saves/transfer")
landsurface_out_dir = pl.Path("saves/landsurface")
routing_out_dir = pl.Path("saves/routing")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 32
sequence_size = 256

subsets = [d.stem for d in transfer_setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

train_functions_dir = transfer_train_dir / functions_subdir
functions = [d.stem for d in train_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

functions = ["lin_lin"]

# Load surrogate models
landsurface_model = SurrogateModel.load(
    save_dir=landsurface_train_dir, gpu=gpu
)
routing_model = SurrogateModel.load(save_dir=routing_train_dir, gpu=gpu)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    # Load cells
    prepare_subset_dir = prepare_dir / subset
    cells_files = prepare_subset_dir / "cells.parquet"
    cells = pd.read_parquet(cells_files)

    # Load template model
    train_functions_dir = transfer_train_dir / functions_subdir
    train_function_dir = train_functions_dir / functions[0]
    transfer_model = TransferModel.load(save_dir=train_function_dir, gpu=gpu)

    # Load transfer directory
    setup_subset_dir = transfer_setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    transfer_x_directory = setup_dataset_dir

    # Load stations
    setup_subset_dir = transfer_setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    setup_files = transfer_x_directory.glob("*.npz")
    setup_files = sorted(setup_files)
    setup_file = setup_files[0]
    with np.load(setup_file) as data:
        stations = data.keys()
        stations = sorted(stations)

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load model
        train_functions_dir = transfer_train_dir / functions_subdir
        train_function_dir = train_functions_dir / function
        transfer_model = TransferModel.load(
            save_dir=train_function_dir, gpu=gpu
        )

        # Setup predicter
        predicter = OrderedModelDataPredicter(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            transfer_order=True,
            integrate_transfer=False,
            integrate_surrogate=False,
            derive_discharge=False,
            gpu=gpu,
        )

        station = stations[0]
        for station in stations:
            print(f"station: {station}")

            # Load transfer meta
            data = AMData().load(
                directories=[transfer_x_directory],
                features=[transfer_model.input_features[0]],
                name=station,
            )
            transfer_x_meta = data.meta
            del data

            # Load landsurface directory
            setup_subset_dir = landsurface_setup_dir / subset
            setup_functions_dir = setup_subset_dir / functions_subdir
            setup_function_dir = setup_functions_dir / function
            setup_dataset_dir = setup_function_dir / "input"
            landsurface_x_directory = setup_dataset_dir

            # Load routing directory
            setup_subset_dir = routing_setup_dir / subset
            setup_functions_dir = setup_subset_dir / functions_subdir
            setup_function_dir = setup_functions_dir / function
            setup_dataset_dir = setup_function_dir / "input"
            routing_x_directory = setup_dataset_dir

            # Load landsurface meta
            data = AMData().load(
                directories=[landsurface_x_directory],
                features=[landsurface_model.input_features[0]],
                name=station,
            )
            landsurface_x_meta = data.meta
            del data

            # Load routing meta
            data = AMData().load(
                directories=[routing_x_directory],
                features=[routing_model.input_features[0]],
                name=station,
            )
            routing_x_meta = data.meta
            del data

            # Load orders
            subset_cells = cells[cells["subset"] == subset]
            orders = subset_cells["order"].to_numpy()
            orders = torch.from_numpy(orders)

            # Predict
            ys = predicter.run(
                transfer_x_features=transfer_model.input_features,
                transfer_x_transformers=transfer_model.input_transformers.values(),
                transfer_x_directory=transfer_x_directory,
                landsurface_x_features=landsurface_model.input_features,
                landsurface_x_transformers=landsurface_model.input_transformers.values(),
                landsurface_x_directory=landsurface_x_directory,
                routing_x_features=routing_model.input_features,
                routing_x_transformers=routing_model.input_transformers.values(),
                routing_x_directory=routing_x_directory,
                orders=orders,
                stations=[station],
                verbose=2,
            )
            transfer_y = ys["transfer_y"]
            landsurface_y = ys["landsurface_y"]
            landsurface_hidden = ys["landsurface_hidden"]
            landsurface_cell = ys["landsurface_cell"]
            routing_y = ys["routing_y"]
            routing_hidden = ys["routing_hidden"]
            routing_cell = ys["routing_cell"]
            transfer_y_meta = transfer_x_meta.copy()
            transfer_y_meta["features"] = transfer_model.output_features
            landsurface_y_meta = landsurface_x_meta.copy()
            landsurface_y_meta["features"] = landsurface_model.output_features
            routing_y_meta = routing_x_meta.copy()
            routing_y_meta["features"] = routing_model.output_features

            # Detransform transform data
            for feature_index, transformer in enumerate(
                transfer_model.output_transformers.values()
            ):
                tensor = transfer_y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                transfer_y[..., [feature_index]] = tensor

            # Detransform landsurface data
            for feature_index, transformer in enumerate(
                landsurface_model.output_transformers.values()
            ):
                tensor = landsurface_y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                landsurface_y[..., [feature_index]] = tensor

            # Detransform routing data
            for feature_index, transformer in enumerate(
                routing_model.output_transformers.values()
            ):
                tensor = routing_y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                routing_y[..., [feature_index]] = tensor

            # Store transfer
            out_subset_dir = transfer_out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=transfer_y_meta, array=transfer_y)
            data.save(directory=out_dataset_dir, name=station)

            # Store landsurface
            out_subset_dir = landsurface_out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=landsurface_y_meta, array=landsurface_y)
            data.save(directory=out_dataset_dir, name=station)

            # Store routing
            out_subset_dir = routing_out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=routing_y_meta, array=routing_y)
            data.save(directory=out_dataset_dir, name=station)

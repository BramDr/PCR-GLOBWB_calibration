import pathlib as pl

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from utils.data.TData import TData
from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from train.utils.TransferLandsurfaceModelDataTrainer import (
    TransferLandsurfaceModelDataTrainer,
)

input_dir = pl.Path("../../../setup/input/transfer")
transfer_setup_dir = pl.Path(
    "../../../setup/subbasins/transfer/saves_developset"
)
landsurface_setup_dir = pl.Path(
    "../../../setup/subbasins/landsurface/saves_developset"
)
transfer_transform_dir = pl.Path("../../../transform/transfer/saves")
landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0
seed = 19920223
nepochs = 30
step_size_up = 5

sample_size = 32
sequence_size = 256
n_linear = 2
hidden_size = 512
dropout_rate = 0.4
learning_rate = 1e-4
transformer_type = "standard"

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

subset = "train"
setup_subset_dir = transfer_setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

functions = ["lin_lin"]

# Load transfer x directories
transfer_x_directories = {}
stationss = {}
subsets = ["train", "validate"]
for subset in subsets:
    setup_subset_dir = transfer_setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    transfer_x_directories[subset] = setup_dataset_dir

    feature_files = setup_dataset_dir.rglob("*.npz")
    feature_file = next(feature_files)
    with np.load(feature_file) as data:
        stations = data.keys()
        stations = sorted(stations)
    stationss[subset] = stations

# Load transfer x transformers
transform_dataset_dir = transfer_transform_dir / "input"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=in_features
)
transfer_x_transformers = transformers.transformers

# Load transfer y transformers
transform_dataset_dir = transfer_transform_dir / "output"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=out_features
)
transfer_y_transformers = transformers.transformers

# Load landsurface model
landsurface_model = SurrogateModel.load(
    save_dir=landsurface_train_dir, gpu=gpu
)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    # Load landsurface x directories
    landsurface_x_directories = {}
    subsets = ["train", "validate"]
    for subset in subsets:
        setup_subset_dir = landsurface_setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "input"
        landsurface_x_directories[subset] = setup_dataset_dir

    # Load landsurface ytrue directories
    landsurface_ytrue_directories = {}
    subsets = ["train", "validate"]
    for subset in subsets:
        setup_subset_dir = landsurface_setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "output"
        landsurface_ytrue_directories[subset] = setup_dataset_dir

    # Setup transfer model
    transfer_model = TransferModel(
        input_size=in_features.size,
        output_size=out_features.size,
        dropout_rate=dropout_rate,
        hidden_sizes=[hidden_size] * n_linear,
        input_features=in_features,
        output_features=out_features,
        input_transformers=transfer_x_transformers,
        output_transformers=transfer_y_transformers,
        gpu=gpu,
        seed=seed,
    )

    # Setup loss, optimizer and scheduler
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(
        params=transfer_model.parameters(), lr=learning_rate
    )
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer=optimizer,
        base_lr=learning_rate * 1e-1,
        max_lr=learning_rate * 1e1,
        step_size_up=step_size_up,
        cycle_momentum=False,
    )

    # Setup trainer
    trainer = TransferLandsurfaceModelDataTrainer(
        transfer_model=transfer_model,
        landsurface_model=landsurface_model,
        sample_size=sample_size,
        sequence_size=sequence_size,
        spinup_steps=2,
        integrate_transfer=True,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        gpu=gpu,
    )

    # Train
    (
        best_loss,
        best_model,
    ) = trainer.run(
        nepochs=nepochs,
        transfer_x_features=in_features,
        landsurface_x_features=landsurface_model.input_features,
        landsurface_ytrue_features=landsurface_model.output_features,
        transfer_x_transformers=transfer_x_transformers.values(),
        landsurface_x_transformers=landsurface_model.input_transformers.values(),
        landsurface_ytrue_transformers=landsurface_model.output_transformers.values(),
        train_stations=stationss["train"],
        train_transfer_x_directories=transfer_x_directories["train"],
        train_landsurface_x_directories=landsurface_x_directories["train"],
        train_landsurface_ytrue_directories=landsurface_ytrue_directories[
            "train"
        ],
        validate_stations=stationss["validate"],
        validate_transfer_x_directories=transfer_x_directories["validate"],
        validate_landsurface_x_directories=landsurface_x_directories[
            "validate"
        ],
        validate_landsurface_ytrue_directories=landsurface_ytrue_directories[
            "validate"
        ],
        verbose=1,
    )
    print(f"best_loss: {best_loss}")

    # Store
    out_functions_dir = out_dir / functions_subdir
    out_function_dir = out_functions_dir / function
    best_model.save(out_function_dir)

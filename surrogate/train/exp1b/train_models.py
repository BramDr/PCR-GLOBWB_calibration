import pathlib as pl

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from nn.TransferModel import TransferModel
from train.utils.BatchModelTrainer import BatchModelTrainer
from utils.load_data.load_transformers import load_transformers
from utils.load_data.load_station_tensors import load_station_tensors
from utils.load_data.load_station_ancillary import load_station_ancillary

prepare_dir = pl.Path("../../prepare/subbasins/saves")
input_dir = pl.Path("../../setup/input/transfer")
setup_dir = pl.Path("../../setup/subbasins/transfer/saves")
transform_dir = pl.Path("../../transform/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0
seed = 19920223
nepochs = 30
step_size_up = 5

sample_size = 32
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
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

# Load details
stationss, _, detailss = load_station_ancillary(prepare_dir=prepare_dir)

# Load x transformers
x_transformers = load_transformers(
    transform_dir=transform_dir,
    dataset="input",
    transformer_type=transformer_type,
    features=in_features,
)

# Load y transformers
y_transformers = load_transformers(
    transform_dir=transform_dir,
    dataset="output",
    transformer_type=transformer_type,
    features=out_features,
)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    state_out = out_dir / functions_subdir / function / "state_dict.pt"
    model_out = out_dir / functions_subdir / function / "model_meta.pkl"
    if state_out.exists() and model_out.exists():
        print("exists, skipping")
        continue

    # Load x data
    xs, _ = load_station_tensors(
        setup_dir=setup_dir,
        dataset="input",
        features=in_features,
        transformers=x_transformers,
        function=function,
        stationss=stationss,
    )

    # Load ytrue data
    ytrues, _ = load_station_tensors(
        setup_dir=setup_dir,
        dataset="output",
        features=out_features,
        transformers=y_transformers,
        function=function,
        stationss=stationss,
    )

    # Setup model
    model = TransferModel(
        input_size=in_features.size,
        output_size=out_features.size,
        dropout_rate=dropout_rate,
        hidden_sizes=[hidden_size] * n_linear,
        input_features=in_features,
        output_features=out_features,
        input_transformers=x_transformers,
        output_transformers=y_transformers,
        gpu=gpu,
        seed=seed,
    )

    # Setup loss, optimizer and scheduler
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(params=model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer=optimizer,
        base_lr=learning_rate * 1e-1,
        max_lr=learning_rate * 1e1,
        step_size_up=step_size_up,
        cycle_momentum=False,
    )

    # Setup trainer
    trainer = BatchModelTrainer(
        model=model,
        sample_size=sample_size,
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
        train_x=xs["train"],
        train_ytrue=ytrues["train"],
        validate_x=xs["validate"],
        validate_ytrue=ytrues["validate"],
        verbose=1,
    )
    print(f"best_loss: {best_loss}")

    # Store
    out_functions_dir = out_dir / functions_subdir
    out_function_dir = out_functions_dir / function
    best_model.save(out_function_dir)

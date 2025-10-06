import pathlib as pl

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from nn.TransferModel import TransferModel
from train.utils.BatchModelDataTrainer import BatchModelDataTrainer
from train.subbasins.utils.load_ancillary import load_ancillary
from train.utils.load_transformers import load_transformers
from train.utils.load_directories import load_directories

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

# Load x directories
x_directories = load_directories(
    setup_dir=setup_dir,
    dataset="input",
)

# Load details
stationss, detailsss = load_ancillary(prepare_dir=prepare_dir)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    # Load ytrue directories
    ytrue_directories = load_directories(
        setup_dir=setup_dir,
        dataset="output",
        function=function,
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
    trainer = BatchModelDataTrainer(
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
        x_features=in_features,
        ytrue_features=out_features,
        x_transformers=x_transformers.values(),
        ytrue_transformers=y_transformers.values(),
        train_x=x_directories["train"],
        train_ytrue=ytrue_directories["train"],
        train_stations=stationss["train"],
        validate_x=x_directories["validate"],
        validate_ytrue=ytrue_directories["validate"],
        validate_stations=stationss["validate"],
        verbose=1,
    )
    print(f"best_loss: {best_loss}")

    # Store
    out_functions_dir = out_dir / functions_subdir
    out_function_dir = out_functions_dir / function
    best_model.save(out_function_dir)

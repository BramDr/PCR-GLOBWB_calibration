import pathlib as pl

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from utils.data.AMData import AMData
from utils.data.TData import TData
from nn.TransferModel import TransferModel
from train.utils.BatchModelTrainer import BatchModelTrainer

input_dir = pl.Path("../../setup/input/transfer")
setup_dir = pl.Path("../../setup/transfer/saves")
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

functions = ["lin_lin"]

# Load x data
xs = {}
subsets = ["train", "validate"]
for subset in subsets:
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    data = AMData().load(directories=[setup_dataset_dir], features=in_features)
    x = torch.from_numpy(data.array)
    xs[subset] = x

# Load x transformers
transform_dataset_dir = transform_dir / "input"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=in_features
)
x_transformers = transformers.transformers

# Load y transformers
transform_dataset_dir = transform_dir / "output"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=out_features
)
y_transformers = transformers.transformers

# Transform x data
for subset in xs.keys():
    x = xs[subset]
    for feature_index, transformer in enumerate(x_transformers.values()):
        tensor = x[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        x[..., [feature_index]] = tensor
    xs[subset] = x

function = functions[0]
for function in functions:
    print(f"function: {function}")

    # Load ytrue data
    ytrues = {}
    subsets = ["train", "validate"]
    for subset in subsets:
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "output"
        data = AMData().load(
            directories=[setup_dataset_dir], features=out_features
        )
        ytrue = torch.from_numpy(data.array)
        ytrues[subset] = ytrue

    # Transform ytrue data
    function_ytrues = {}
    for subset in ytrues.keys():
        ytrue = ytrues[subset]  # No need to clone ytrue
        for feature_index, transformer in enumerate(y_transformers.values()):
            tensor = ytrue[..., [feature_index]]
            tensor = transformer.transform(data=tensor)
            ytrue[..., [feature_index]] = tensor
        function_ytrues[subset] = ytrue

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
        train_ytrue=function_ytrues["train"],
        validate_x=xs["validate"],
        validate_ytrue=function_ytrues["validate"],
        verbose=1,
    )
    print(f"best_loss: {best_loss}")

    # Store
    out_functions_dir = out_dir / functions_subdir
    out_function_dir = out_functions_dir / function
    best_model.save(out_function_dir)

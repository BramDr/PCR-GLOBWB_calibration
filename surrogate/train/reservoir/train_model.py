import pathlib as pl

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from utils.data.AMData import AMData
from utils.data.TData import TData
from nn.SurrogateModel import SurrogateModel
from train.utils.SequentialModelTrainer import SequentialModelTrainer

input_dir = pl.Path("../../setup/input/routing")
setup_dir = pl.Path("../../setup/reservoir/saves")
transform_dir = pl.Path("../../transform/reservoir/saves")
out_dir = pl.Path("saves")
gpu = 0
nepochs = 60
step_size_up = 10

size = 128
sample_size = 32
sequence_size = 768
n_lstm = 1
n_in_linear = 1
n_out_linear = 1
dropout_rate = 0.7
learning_rate = 1e-5
transformer_type = "sqrt_standard"

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

# Load x data
xs = {}
subsets = ["train", "validate"]
for subset in subsets:
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    data = AMData().load(directories=[setup_dataset_dir], features=in_features)
    print(data)
    x = torch.from_numpy(data.array)
    xs[subset] = x

# Load x transformers
transform_dataset_dir = transform_dir / "input"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=in_features
)
x_transformers = transformers.transformers

# Transform x data
for subset in xs.keys():
    x = xs[subset]
    for feature_index, transformer in enumerate(x_transformers.values()):
        tensor = x[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        x[..., [feature_index]] = tensor
    xs[subset] = x

# Load ytrue data
ytrues = {}
subsets = ["train", "validate"]
for subset in subsets:
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "output"
    data = AMData().load(
        directories=[setup_dataset_dir], features=out_features
    )
    print(data)
    ytrue = torch.from_numpy(data.array)
    ytrues[subset] = ytrue

# Load ytrue transformers
transform_dataset_dir = transform_dir / "output"
transform_transformer_dir = transform_dataset_dir / transformer_type
transformers = TData().load(
    directory=transform_transformer_dir, features=out_features
)
y_transformers = transformers.transformers
y_transformers["discharge_flux"] = x_transformers["upstream_discharge_flux"]
y_transformers["discharge_mean"] = x_transformers["upstream_discharge_mean"]

# Transform ytrue data
for subset in ytrues.keys():
    ytrue = ytrues[subset]
    for feature_index, transformer in enumerate(y_transformers.values()):
        tensor = ytrue[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        ytrue[..., [feature_index]] = tensor
    ytrues[subset] = ytrue

model = SurrogateModel(
    input_size=in_features.size,
    output_size=out_features.size,
    n_lstm=n_lstm,
    dropout_rate=dropout_rate,
    in_hidden_sizes=[size] * n_in_linear,
    out_hidden_sizes=[size] * n_out_linear,
    input_features=in_features,
    output_features=out_features,
    input_transformers=x_transformers,
    output_transformers=y_transformers,
    gpu=gpu,
)
print(model)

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
trainer = SequentialModelTrainer(
    model=model,
    sample_size=sample_size,
    sequence_size=sequence_size,
    spinup_steps=1,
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
best_model.save(out_dir)

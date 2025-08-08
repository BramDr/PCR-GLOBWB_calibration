import pathlib as pl
import pstats
import cProfile
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from utils.data.AMData import AMData
from utils.data.TData import TData
from nn.SurrogateModel import SurrogateModel
from train.utils.SequentialModelTrainer import SequentialModelTrainer

# torch.cuda.set_sync_debug_mode("warn")

input_dir = pl.Path("../../setup/input/routing")
setup_dir = pl.Path("../../setup/lake/saves")
transform_dir = pl.Path("../../transform/lake/saves")
out_file = pl.Path("profile_stats.pkl")
gpu = 0
seed = 19920223
nepochs = 5

size = 128  # Example size, can be changed as needed

sample_size = 32
sequence_size = 768
n_lstm = 1
n_in_linear = 1
n_out_linear = 1
dropout_rate = 0.25
learning_rate = 1e-5
transformer_type = "log_standard"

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
    x = torch.from_numpy(data.array)
    xs[subset] = x

# Load x transformers
transform_dataset_dir = transform_dir / "input"
transform_transformer_dir = transform_dataset_dir / transformer_type
x_transformers = TData().load(
    directory=transform_transformer_dir, features=in_features
)

# Load ytrue data
ytrues = {}
subsets = ["train", "validate"]
for subset in subsets:
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "output"
    data = AMData().load(
        directories=[setup_dataset_dir], features=out_features
    )
    ytrue = torch.from_numpy(data.array)
    ytrues[subset] = ytrue

# Load ytrue transformers
transform_dataset_dir = transform_dir / "output"
transform_transformer_dir = transform_dataset_dir / transformer_type
y_transformers = TData().load(
    directory=transform_transformer_dir, features=out_features
)
y_transformers.transformers["discharge_flux"] = x_transformers.transformers[
    "upstream_discharge_flux"
]
y_transformers.transformers["discharge_mean"] = x_transformers.transformers[
    "upstream_discharge_mean"
]

# Transform data
for subset in xs.keys():
    x = xs[subset]
    ytrue = ytrues[subset]
    for feature_index, feature in enumerate(in_features):
        transformer = x_transformers.transformers[feature]
        tensor = x[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        x[..., [feature_index]] = tensor
    for feature_index, feature in enumerate(out_features):
        transformer = y_transformers.transformers[feature]
        tensor = ytrue[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        ytrue[..., [feature_index]] = tensor
    xs[subset] = x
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
    input_transformers=x_transformers.transformers,
    output_transformers=y_transformers.transformers,
    gpu=gpu,
)

# Setup loss, optimizer and scheduler
loss_fn = nn.MSELoss()
optimizer = optim.Adam(params=model.parameters(), lr=learning_rate)
scheduler = optim.lr_scheduler.CyclicLR(
    optimizer=optimizer,
    base_lr=learning_rate * 1e-1,
    max_lr=learning_rate * 1e1,
    step_size_up=10,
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

# with warnings.catch_warnings():
#     warnings.simplefilter("error")
cProfile.run(
    "trainer.run( \
        nepochs=nepochs,\
        train_x=xs['train'],\
        train_ytrue=ytrues['train'],\
        validate_x=xs['validate'],\
        validate_ytrue=ytrues['validate'] \
    )",
    filename=out_file,
)

# load stats
stats = pstats.Stats(str(out_file))
stats.sort_stats(pstats.SortKey.TIME)
stats.print_stats(0.1)
stats.sort_stats(pstats.SortKey.CUMULATIVE)
stats.print_stats(0.1)

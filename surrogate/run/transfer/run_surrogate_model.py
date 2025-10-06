import pathlib as pl

import pandas as pd
import torch

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from utils.types.WATERBODY_TYPES import WATERBODY_TYPES
from run.utils.SurrogateModelRunner import SurrogateModelRunner


prepare_dir = pl.Path("../../prepare/transfer/saves")
landsurface_setup_dir = pl.Path(
    "../../setup/transfer/saves_landsurface_subset"
)
routing_setup_dir = pl.Path("../../setup/transfer/saves_routing_subset")
landsurface_train_dir = pl.Path("../../train/landsurface/saves")
routing_train_dirs = {
    WATERBODY_TYPES.RIVER: pl.Path("../../train/river/saves"),
    WATERBODY_TYPES.LAKE: pl.Path("../../train/lake/saves"),
    WATERBODY_TYPES.RESERVOIR: pl.Path("../../train/reservoir/saves"),
}
landsurface_dir_out = pl.Path("saves_landsurface")
routing_dir_out = pl.Path("saves_routing")
sizes_subdir = pl.Path("sizes")
functions_subdir = pl.Path("functions")
size = "128"
function = "lin_lin"
subset = "test"
gpu = 0

sample_size = 32
sequence_size = 128

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)
ldd_file = prepare_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

cells = cells.loc[cells["subset"] == subset]
ldd = ldd.loc[cells.index]

# Load model
train_dir = landsurface_train_dir
train_sizes_dir = train_dir / sizes_subdir
train_size_dir = train_sizes_dir / size
landsurface_model = SurrogateModel.load(save_dir=train_size_dir, gpu=gpu)
print(landsurface_model)

routing_models = {}
for waterbody_type, train_dir in routing_train_dirs.items():
    train_sizes_dir = train_dir / sizes_subdir
    train_size_dir = train_sizes_dir / size
    model = SurrogateModel.load(save_dir=train_size_dir, gpu=gpu)
    print(model)
    routing_models[waterbody_type] = model

# Setup predicter
runner = SurrogateModelRunner(
    landsurface_model=landsurface_model,
    routing_models=routing_models,
    sample_size=sample_size,
    sequence_size=sequence_size,
    ldd=ldd,
    integrate_landsurface=True,
    derive_discharge=False,
    gpu=gpu,
)

# Load x data
setup_dir = landsurface_setup_dir
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
setup_function_dir = setup_functions_dir / function
setup_dataset_dir = setup_function_dir / "input"
data = AMData().load(
    directories=[setup_dataset_dir], features=landsurface_model.input_features
)
print(data)
landsurface_x = torch.from_numpy(data.array)
x_meta = data.meta
samples = torch.from_numpy(x_meta["samples"])

setup_dir = routing_setup_dir
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
setup_function_dir = setup_functions_dir / function
setup_dataset_dir = setup_function_dir / "input"
data = AMData().load(
    directories=[setup_dataset_dir],
    features=routing_models[WATERBODY_TYPES.RIVER].input_features,
)
print(data)
routing_x = torch.from_numpy(data.array)

# Transform x data
for feature_index, transformer in enumerate(
    landsurface_model.input_transformers.values()
):
    tensor = landsurface_x[..., [feature_index]]
    tensor = transformer.transform(data=tensor)
    landsurface_x[..., [feature_index]] = tensor

ldd_samples = ldd.loc[samples]
for waterbody_type, model in routing_models.items():
    selection = (ldd_samples["waterbody_type"] == waterbody_type.value).values
    waterbody_x = routing_x[:, selection, :]
    for feature_index, transformer in enumerate(
        model.input_transformers.values()
    ):
        tensor = waterbody_x[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        waterbody_x[..., [feature_index]] = tensor
    routing_x[:, selection, :] = waterbody_x

# Predict
runner.run(
    landsurface_x=landsurface_x,
    routing_x=routing_x,
    samples=samples,
    verbose=1,
)

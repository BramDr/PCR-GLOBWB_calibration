import pathlib as pl

import torch
import pandas as pd

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from utils.types.WATERBODY_TYPES import WATERBODY_TYPES
from predict.utils.WaterbodyModelPredicter import WaterbodyModelPredicter


prepare_dir = pl.Path("../../../prepare/transfer/saves")
setup_dir = pl.Path("../../../setup/global/routing/saves")
river_train_dir = pl.Path("../../../train/river/saves")
reservoir_train_dir = pl.Path("../../../train/reservoir/saves")
lake_train_dir = pl.Path("../../../train/lake/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 32
sequence_size = 256

cells_files = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_files)

ldd_file = prepare_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)
subset = subsets[0]
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

# Load model
river_model = SurrogateModel.load(save_dir=river_train_dir, gpu=gpu)
reservoir_model = SurrogateModel.load(save_dir=reservoir_train_dir, gpu=gpu)
lake_model = SurrogateModel.load(save_dir=lake_train_dir, gpu=gpu)
routing_models = {
    WATERBODY_TYPES.RIVER: river_model,
    WATERBODY_TYPES.RESERVOIR: reservoir_model,
    WATERBODY_TYPES.LAKE: lake_model,
}

# Setup predicter
predicter = WaterbodyModelPredicter(
    river_model=river_model,
    reservoir_model=reservoir_model,
    lake_model=lake_model,
    sample_size=sample_size,
    sequence_size=sequence_size,
    derive=True,
    gpu=gpu,
)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load data
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "input"
        data = AMData().load(
            directories=[setup_dataset_dir],
            features=river_model.input_features,
        )
        print(data)
        x = torch.from_numpy(data.array)
        x_meta = data.meta.copy()

        subset_ldd = ldd.loc[x_meta["samples"]]
        waterbody_types = subset_ldd["waterbody_type"].to_numpy()
        waterbody_types = torch.from_numpy(waterbody_types)

        # Transform data
        for waterbody_type in WATERBODY_TYPES:
            selection = waterbody_types == waterbody_type.value
            model = routing_models[waterbody_type]
            for feature_index, transformer in enumerate(
                model.input_transformers.values()
            ):
                tensor = x[:, selection, [feature_index]]
                tensor = transformer.transform(data=tensor)
                x[:, selection, [feature_index]] = tensor
        print(x.shape)

        # Predict
        ys = predicter.run(
            x=x,
            waterbody_types=waterbody_types,
            verbose=2,
        )
        y = ys["y"]
        hidden = ys["hidden"]
        cell = ys["cell"]
        y_meta = x_meta.copy()
        y_meta["features"] = model.output_features

        # Detransform y data
        for waterbody_type in WATERBODY_TYPES:
            selection = waterbody_types == waterbody_type.value
            model = routing_models[waterbody_type]
            for feature_index, transformer in enumerate(
                model.output_transformers.values()
            ):
                tensor = y[:, selection, [feature_index]]
                tensor = transformer.detransform(data=tensor)
                y[:, selection, [feature_index]] = tensor

        # Store
        out_subset_dir = out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"

        data = AMData(meta=y_meta, array=y)
        data.save(directory=out_dataset_dir)

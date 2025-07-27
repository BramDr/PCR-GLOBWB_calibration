import pathlib as pl

import torch
import numpy as np

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SequentialModelDataPredicter import (
    SequentialModelDataPredicter,
)


setup_dir = pl.Path("../../../setup/subbasins/landsurface/saves_developset")
train_dir = pl.Path("../../../train/landsurface/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 32
sequence_size = 256

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)
subset = subsets[0]
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

# Load model
model = SurrogateModel.load(save_dir=train_dir, gpu=gpu)

# Setup predicter
predicter = SequentialModelDataPredicter(
    model=model,
    sample_size=sample_size,
    sequence_size=sequence_size,
    gpu=gpu,
)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load stations
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "input"
        setup_files = setup_dataset_dir.glob("*.npz")
        setup_file = next(setup_files)
        with np.load(setup_file) as data:
            stations = data.keys()
            stations = sorted(stations)

        station = stations[0]
        for station in stations:
            print(f"station: {station}")

            # Load directory
            setup_subset_dir = setup_dir / subset
            setup_functions_dir = setup_subset_dir / functions_subdir
            setup_function_dir = setup_functions_dir / function
            setup_dataset_dir = setup_function_dir / "input"
            x_directory = setup_dataset_dir

            # Load meta
            data = AMData().load(
                directories=[x_directory],
                features=[model.input_features[0]],
                name=station,
            )
            x_meta = data.meta
            del data

            # Predict
            ys = predicter.run(
                x_features=model.input_features,
                x_transformers=model.input_transformers.values(),
                x_directory=x_directory,
                stations=[station],
                verbose=2,
            )
            y = ys["y"]
            hidden = ys["hidden"]
            cell = ys["cell"]
            y_meta = x_meta.copy()
            y_meta["features"] = model.output_features

            # Detransform y data
            for feature_index, transformer in enumerate(
                model.output_transformers.values()
            ):
                tensor = y[..., [feature_index]]
                tensor = transformer.detransform(data=tensor)
                y[..., [feature_index]] = tensor

            # Store
            out_subset_dir = out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / "output"

            data = AMData(meta=y_meta, array=y)
            data.save(directory=out_dataset_dir, name=station)

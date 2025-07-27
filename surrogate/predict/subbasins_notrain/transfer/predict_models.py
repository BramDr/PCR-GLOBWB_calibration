import pathlib as pl

import numpy as np

from nn.TransferModel import TransferModel
from utils.data.AMData import AMData
from predict.utils.BatchModelDataPredicter import BatchModelDataPredicter


setup_dir = pl.Path("../../../setup/subbasins/transfer/saves_developset")
train_dir = pl.Path("../../../train/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0

sample_size = 256

train_functions_dir = train_dir / functions_subdir
functions = [d.stem for d in train_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    # Load template model
    train_functions_dir = train_dir / functions_subdir
    train_function_dir = train_functions_dir / functions[0]
    model = TransferModel.load(save_dir=train_function_dir, gpu=gpu)

    # Load directory
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    x_directory = setup_dataset_dir

    # Load stations
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    setup_files = x_directory.glob("*.npz")
    setup_files = sorted(setup_files)
    setup_file = setup_files[0]
    with np.load(setup_file) as data:
        stations = data.keys()
        stations = sorted(stations)

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load model
        train_functions_dir = train_dir / functions_subdir
        train_function_dir = train_functions_dir / function
        model = TransferModel.load(save_dir=train_function_dir, gpu=gpu)

        # Setup predicter
        predicter = BatchModelDataPredicter(
            model=model, sample_size=sample_size, gpu=gpu
        )

        station = stations[0]
        for station in stations:
            print(f"station: {station}")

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

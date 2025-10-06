import pathlib as pl

import torch

from nn.TransferModel import TransferModel
from utils.data.AMData import AMData
from predict.utils.BatchModelPredicter import BatchModelPredicter
from predict.utils.load_tensors import load_tensors


setup_dir = pl.Path("../../../setup/worldwide/transfer/saves")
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

    # Load data
    x, x_meta = load_tensors(
        setup_dir=setup_dir,
        dataset="input",
        features=model.input_features,
        transformers=model.input_transformers,
        subsets=[subset],
        function=function,
    )
    x = x[subset]
    x_meta = x_meta[subset]

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        # Load model
        train_functions_dir = train_dir / functions_subdir
        train_function_dir = train_functions_dir / function
        model = TransferModel.load(save_dir=train_function_dir, gpu=gpu)

        # Setup predicter
        predicter = BatchModelPredicter(model=model, sample_size=sample_size, gpu=gpu)

        # Predict
        ys = predicter.run(x=x, verbose=1)
        y = ys["y"]
        y_meta = x_meta.copy()
        y_meta["features"] = model.output_features

        # Detransform y data
        for feature_index, transformer in enumerate(model.output_transformers.values()):
            tensor = y[..., [feature_index]]
            tensor = transformer.detransform(data=tensor)
            y[..., [feature_index]] = tensor

        # Store
        out_subset_dir = out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"

        data = AMData(meta=y_meta, array=y)
        data.save(directory=out_dataset_dir)

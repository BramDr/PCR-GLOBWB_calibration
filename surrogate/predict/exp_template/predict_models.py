import pathlib as pl

from nn.TransferModel import TransferModel
from utils.data.AMData import AMData
from predict.utils.BatchModelPredicter import BatchModelPredicter
from utils.load_data.load_tensors import load_tensors


setup_dir = pl.Path("../../setup/{setup_subdir}/transfer/saves")
train_dir = pl.Path("../../train/{train_subdir}/saves")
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
    if subset != "test":
        continue
    print(f"subset: {subset}")

    # Load template model
    train_functions_dir = train_dir / functions_subdir
    train_function_dir = train_functions_dir / functions[0]
    model = TransferModel.load(save_dir=train_function_dir, gpu=gpu)

    # Load x data
    x, x_meta = load_tensors(
        setup_dir=setup_dir,
        dataset="input",
        features=model.input_features,
        transformers=model.input_transformers,
        subsets=[subset],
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

        all_exist = True
        out_subset_dir = out_dir / subset
        out_functions_dir = out_subset_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        for feature in model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        if all_exist:
            print("exists, skipping")
            continue

        # Setup predicter
        predicter = BatchModelPredicter(
            model=model,
            sample_size=sample_size,
            gpu=gpu,
        )

        # Predict
        ys = predicter.run(
            x=x,
            verbose=1,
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
        data.save(directory=out_dataset_dir)

        # Delete
        del ys
        del y
        del y_meta
        del data

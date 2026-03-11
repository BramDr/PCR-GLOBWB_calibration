import pathlib as pl

import torch
import pandas as pd

from nn.TransferModel import TransferModel
from predict.utils.BatchModelPredicter import BatchModelPredicter
from utils.load_data.load_tensors import load_tensors


def permute(
    tensor: torch.Tensor,
    permutation: str,
) -> torch.Tensor:
    if permutation == "min":
        return torch.min(tensor)
    elif permutation == "max":
        return torch.max(tensor)
    elif permutation == "mean":
        return torch.mean(tensor)
    elif permutation == "replace":
        indices = torch.randperm(tensor.size(0))
        return tensor[indices]
    else:
        raise ValueError(f"Unknown permutation: {permutation}")


setup_dir = pl.Path("../../setup/worldwide/transfer/saves")
train_dir = pl.Path("../../train/exp2c_equifinality/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
repeats_subdir = pl.Path("repeats")
subset = "test"
gpu = 0

permutations = ["mean", "replace"]

sample_size = 256

train_functions_dir = train_dir / functions_subdir
functions = [d.stem for d in train_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)
train_function_dir = train_functions_dir / functions[0]
train_repeats_dir = train_function_dir / repeats_subdir
repeats = [d.stem for d in train_repeats_dir.iterdir() if d.is_dir()]
repeats = sorted(repeats)

# Load template model
train_functions_dir = train_dir / functions_subdir
train_function_dir = train_functions_dir / functions[0]
train_repeats_dir = train_function_dir / repeats_subdir
train_repeat_dir = train_repeats_dir / repeats[0]
model = TransferModel.load(save_dir=train_repeat_dir, gpu=gpu)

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

    repeat = repeats[0]
    for repeat in repeats:
        print(f"repeat: {repeat}")

        # Load model
        train_functions_dir = train_dir / functions_subdir
        train_function_dir = train_functions_dir / function
        train_repeats_dir = train_function_dir / repeats_subdir
        train_repeat_dir = train_repeats_dir / repeat
        model = TransferModel.load(save_dir=train_repeat_dir, gpu=gpu)

        # Setup predicter
        predicter = BatchModelPredicter(
            model=model, sample_size=sample_size, gpu=gpu
        )

        # Predict
        ys = predicter.run(x=x, verbose=1)
        y = ys["y"]

        for feature_index, feature in enumerate(model.input_features):
            print(f"feature: {feature}")
            x_feature = x[..., [feature_index]]

            out_subset_dir = out_dir / subset
            out_functions_dir = out_subset_dir / functions_subdir
            out_function_dir = out_functions_dir / function
            out_repeats_dir = out_function_dir / repeats_subdir
            out_repeat_dir = out_repeats_dir / repeat
            out_dataset_dir = out_repeat_dir / "output"
            importance_out = out_dataset_dir / f"{feature}_importance.csv"
            if importance_out.exists():
                print("Exists, skipping")
                continue

            importances = []

            for permutation in permutations:
                print(f"permutation: {permutation}")

                x_feature_permuted = permute(
                    x_feature.clone(),
                    permutation=permutation,
                )
                x[..., [feature_index]] = x_feature_permuted

                ys = predicter.run(x=x, verbose=0)
                y_permuted = ys["y"]

                mse = torch.mean((y - y_permuted) ** 2, dim=0)

                importance = pd.DataFrame(
                    {
                        "out_feature": model.output_features,
                        "mse": mse,
                    }
                )
                importance["in_feature"] = feature
                importance["permutation"] = permutation
                importance["function"] = function
                importance["repeat"] = repeat
                importances.append(importance)

            x[..., [feature_index]] = x_feature

            importance = pd.concat(importances, ignore_index=True)

            # Store
            importance_out.parent.mkdir(parents=True, exist_ok=True)
            importance.to_csv(importance_out, index=False)

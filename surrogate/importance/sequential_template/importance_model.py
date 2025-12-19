import pathlib as pl

import torch
import pandas as pd

from nn.SurrogateModel import SurrogateModel
from predict.utils.SequentialModelPredicter import SequentialModelPredicter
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
        indices = torch.randperm(tensor.size(-2))
        return tensor[..., indices, :]
    else:
        raise ValueError(f"Unknown permutation: {permutation}")


setup_dir = pl.Path("../../setup/{setup_subdir}/saves")
train_dir = pl.Path("../../train/{train_subdir}/saves")
out_dir = pl.Path("saves")
subset = "test"
gpu = 0

permutations = ["mean", "replace"]

sample_size = 256
sequence_size = 256

# Load template model
model = SurrogateModel.load(save_dir=train_dir, gpu=gpu)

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

# Setup predicter
predicter = SequentialModelPredicter(
    model=model,
    sample_size=sample_size,
    sequence_size=sequence_size,
    gpu=gpu,
)

# Predict
ys = predicter.run(x=x, verbose=2)
y = ys["y"]

for feature_index, feature in enumerate(model.input_features):
    print(f"feature: {feature}")
    x_feature = x[..., [feature_index]]

    out_subset_dir = out_dir / subset
    out_dataset_dir = out_subset_dir / "output"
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

        mse = torch.mean((y - y_permuted) ** 2, dim=(0, 1))

        importance = pd.DataFrame(
            {
                "out_feature": model.output_features,
                "mse": mse,
            }
        )
        importance["in_feature"] = feature
        importance["permutation"] = permutation
        importances.append(importance)

    x[..., [feature_index]] = x_feature

    importance = pd.concat(importances, ignore_index=True)

    # Store
    importance_out.parent.mkdir(parents=True, exist_ok=True)
    importance.to_csv(importance_out, index=False)

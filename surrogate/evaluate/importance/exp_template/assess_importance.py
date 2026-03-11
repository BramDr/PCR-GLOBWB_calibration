import pathlib as pl
import pickle as pkl

import pandas as pd
import numpy as np

functions_dir = pl.Path("../../../setup/transfer/functions")
save_dir = pl.Path("../../../importance/{train_subdir}/saves")
out_dir = pl.Path("saves")
dataset = "output"

save_dataset_dirs = save_dir.rglob(f"{dataset}/")
save_dataset_dirs = sorted(save_dataset_dirs)

corrects = {}

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    print(f"dataset_dir: {dataset_dir}")

    function = dataset_dir.parent.name
    functions_function_dir = functions_dir / function

    out_dataset_dir = out_dir / dataset_dir

    importance_files = save_dataset_dir.rglob("*_importance.csv")
    importance_files = sorted(importance_files)

    importances = []
    for importance_file in importance_files:
        importance = pd.read_csv(importance_file)
        importances.append(importance)
    importance = pd.concat(importances)
    importance = importance.loc[importance["permutation"] == "replace"]

    function_corrects = {}

    features = importance["out_feature"].unique()

    feature = features[0]
    for feature in features:
        function_file = functions_function_dir / f"{feature}_func.pkl"
        with open(function_file, "rb") as f:
            instance = pkl.load(f)
        function_features = instance.features

        importance_feature = importance[importance["out_feature"] == feature]
        importance_feature = importance_feature.sort_values(
            by="mse", ascending=False
        )
        important_features = importance_feature["in_feature"].values[
            : len(function_features)
        ]

        correct_features = any(np.isin(important_features, function_features))
        correct = {
            "correct": [correct_features],
        }
        correct = pd.DataFrame(correct)
        function_corrects[feature] = correct
    correct = pd.concat(
        function_corrects, names=["out_feature"], ignore_index=True
    )
    corrects[function] = correct
correct = pd.concat(corrects, names=["function", "out_feature"])
print(correct.mean())

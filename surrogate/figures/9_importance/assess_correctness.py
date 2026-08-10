import pathlib as pl
import pickle as pkl

import pandas as pd
import numpy as np

functions_dir = pl.Path("../../setup/transfer/functions")
save_dir = pl.Path("../../importance")
out_dir = pl.Path("saves")
dataset = "output"

save_dataset_dirs = save_dir.rglob(f"{dataset}/")
save_dataset_dirs = sorted(save_dataset_dirs)

corrects = []

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    experiment = dataset_dir.parts[0]
    function = dataset_dir.parent.name
    if not experiment.startswith("exp"):
        continue
    if experiment.endswith("_equifinality"):
        continue
    print(f"dataset_dir: {dataset_dir}")

    importance_files = save_dataset_dir.rglob("*_importance.csv")
    importance_files = sorted(importance_files)

    importances = []
    for importance_file in importance_files:
        importance = pd.read_csv(importance_file)
        importances.append(importance)
    importance = pd.concat(importances)
    importance = importance.loc[importance["permutation"] == "replace"]

    features = importance["out_feature"].unique()

    feature = features[0]
    for feature in features:
        functions_function_dir = functions_dir / function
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

        correct = any(np.isin(important_features, function_features))
        correct = {"correct": [correct]}
        correct = pd.DataFrame(correct)
        correct["out_feature"] = feature
        correct["function"] = function
        correct["experiment"] = experiment
        corrects.append(correct)

correct = pd.concat(corrects, ignore_index=True)
correct = correct.set_index(["experiment", "function", "out_feature"])
correct = correct.groupby(["experiment"]).agg({"correct": ["mean", "std"]})
correct.columns = ["mean", "std"]
correct = correct * 100

primary = None
string = ""
exp, row = next(iter(correct.iterrows()))
for exp, row in correct.iterrows():
    exp_primary = exp[:4]
    if exp_primary != primary:
        primary = exp_primary
        string += f"{exp_primary[-1]} &"
    else:
        string += " &"

    secondary = exp[4:].upper()
    if secondary == "C":
        secondary = "D"
    elif secondary == "BC":
        secondary = "C"
    string += f"{secondary} &"

    string += f"{row['mean']:.2f} &"
    string += f"{row['std']:.2f} \\\\\n"
print(string)

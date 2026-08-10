import pathlib as pl
import pickle as pkl

import pandas as pd

from figures.utils.mapping import parameter_names

functions_dir = pl.Path("../../setup/transfer/functions")
save_dir = pl.Path("../../importance")
out_dir = pl.Path("saves")
dataset = "output"

save_dataset_dirs = save_dir.rglob(f"{dataset}/")
save_dataset_dirs = sorted(save_dataset_dirs)

consistents = []

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    experiment = dataset_dir.parts[0]
    function = dataset_dir.parent.parent.parent.name
    repeat = dataset_dir.parent.name
    if experiment != "exp2c_equifinality":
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

        consistent = {"features": important_features}
        consistent = pd.DataFrame(
            consistent, index=list(range(len(important_features)))
        )
        consistent["out_feature"] = feature
        consistent["function"] = function
        consistent["experiment"] = experiment
        consistent["repeat"] = repeat
        consistents.append(consistent)

consistent = pd.concat(consistents, ignore_index=True)
consistent = consistent.set_index(
    ["experiment", "function", "repeat", "out_feature"]
)
consistent = consistent.sort_index()

feature_size = consistent.groupby(
    [
        "experiment",
        "function",
        "repeat",
        "out_feature",
    ]
).agg({"features": "count"})
feature_size.columns = ["feature_size"]

features_unique = consistent.groupby(
    [
        "experiment",
        "function",
        "out_feature",
    ]
).agg(lambda x: x.value_counts().index)
features_unique.columns = ["features_unique"]

consistent = consistent.merge(
    feature_size,
    left_index=True,
    right_index=True,
)
consistent = consistent.merge(
    features_unique,
    left_index=True,
    right_index=True,
)

consistent = consistent.reset_index()
consistent["is_common"] = None
for idx, row in consistent.iterrows():
    feature_size_row = row["feature_size"]
    features_unique_row = row["features_unique"]
    most_common_row = features_unique_row[:feature_size_row]
    is_common_row = row["features"] in most_common_row
    consistent.loc[idx, "is_common"] = is_common_row

consistent_agg = consistent.groupby(
    ["experiment", "function", "repeat", "out_feature"]
).agg({"is_common": "max"})

consistent_agg_print = consistent_agg.agg({"is_common": ["mean", "std"]})
consistent_agg_print = consistent_agg_print * 100
print(consistent_agg_print)

consistent_agg_print = consistent_agg.groupby(["out_feature"]).agg(
    {"is_common": ["mean", "std"]}
)
consistent_agg_print.columns = ["mean", "std"]
consistent_agg_print = consistent_agg_print * 100

string = ""
feature, row = next(iter(consistent_agg.iterrows()))
for feature, row in consistent_agg.iterrows():
    feature_name = parameter_names[feature]
    string += f"{feature_name} &"
    string += f" {row['mean']:.2f} &"
    string += f" {row['std']:.2f} \\\\\n"
print(string)

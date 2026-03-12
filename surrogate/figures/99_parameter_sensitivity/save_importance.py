import pathlib as pl

import pandas as pd

save_dirs = [
    pl.Path("../../importance/landsurface/saves"),
    pl.Path("../../importance/routing/saves"),
]
out_dir = pl.Path("saves")
dataset = "output"
subset = "test"

importances = []
save_dir = save_dirs[0]
for save_dir in save_dirs:
    print(f"save_dir: {save_dir}")
    save_subset_dir = save_dir / subset
    save_dataset_dir = save_subset_dir / dataset
    importance_files = save_dataset_dir.rglob("*_importance.csv")
    importance_files = sorted(importance_files)
    importance_file = importance_files[0]
    for importance_file in importance_files:
        feature = importance_file.stem.split("_importance")[0]
        importance = pd.read_csv(
            importance_file, index_col=["in_feature", "out_feature"]
        )
        importance = importance.loc[importance["permutation"] == "replace"]
        importance = importance.drop(columns=["permutation"])
        importances.append(importance)
importance = pd.concat(importances)

reference = importance.copy()
reference = reference.groupby("out_feature")
reference = reference.agg({"mse": "max"})
reference.columns = ["max"]

importance = importance.merge(
    reference,
    how="outer",
    left_index=True,
    right_index=True,
)
assert not importance.isna().any().any()
importance["value"] = importance["mse"] / importance["max"] * 100
importance = importance.drop(columns=["mse", "max"])

importance_out = out_dir / "importance.csv"
importance_out.parent.mkdir(parents=True, exist_ok=True)
importance.to_csv(importance_out)

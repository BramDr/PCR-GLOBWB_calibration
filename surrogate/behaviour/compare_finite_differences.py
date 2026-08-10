import pathlib as pl

import numpy as np
import pandas as pd

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
valid_metrics = [
    ("mean", "evapotranspiration"),
    ("mean", "snow_water_equivalent_active"),
    ("mean", "discharge_flux"),
    # ("std", "evapotranspiration"),
    # ("std", "snow_water_equivalent_active"),
    # ("std", "discharge_flux"),
    ("std", "total_water_thickness_anomaly"),
    ("std", "upper_storage_anomaly"),
]

pairs_file = save_dir / "pairs.csv"
pairs = pd.read_csv(pairs_file)

diffs_file = out_dir / f"diffs.parquet"
diffs = pd.read_parquet(diffs_file)

diffs = diffs.reset_index()
diffs = diffs.pivot(
    index=["agg", "feature", "index"], columns=["mode"], values=["difference"]
)
diffs = diffs.reset_index()

metrics = {}
for (agg, feature), group in diffs.groupby(["agg", "feature"]):
    if (agg, feature) not in valid_metrics:
        continue
    fd_setup = group["difference"]["setup"].values
    fd_predict = group["difference"]["predict"].values

    metric = {
        "pearson_r": np.corrcoef(fd_setup, fd_predict)[0, 1],
        "sign_agreement": np.mean(np.sign(fd_setup) == np.sign(fd_predict)),
        "mae": np.mean(np.abs(fd_setup - fd_predict)),
        "rmse": np.sqrt(np.mean((fd_setup - fd_predict) ** 2)),
        "n_pairs": len(group),
    }
    metric = pd.DataFrame(metric, index=[0])
    metrics[(agg, feature)] = metric
metric = pd.concat(metrics, names=["agg", "feature"])
metric = metric.reset_index()

print(
    metric.agg(
        {
            "pearson_r": "median",
            "sign_agreement": "median",
            "mae": "median",
            "rmse": "median",
        }
    )
)

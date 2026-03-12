import pathlib as pl
import pandas as pd

import plotnine as pn

from figures.utils.mapping import observation_names

metric_dir = pl.Path("saves")


metrics = []
metric_files = metric_dir.rglob("*_metrics.csv")
metric_files = sorted(metric_files)
for metric_file in metric_files:
    feature = metric_file.stem.split("_metrics")[0]
    metric = pd.read_csv(metric_file)
    metric["feature"] = feature
    metrics.append(metric)
metric = pd.concat(metrics, ignore_index=True)

metric_agg = metric.groupby(["feature"])
metric_agg = metric_agg.agg({"r": "mean"})
metric_agg = metric_agg.sort_values(by="r", ascending=False)
print(metric_agg)

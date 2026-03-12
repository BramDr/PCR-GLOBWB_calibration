import pathlib as pl
import pandas as pd

import plotnine as pn

from figures.utils.mapping import observation_names

predict_names = {
    "artificial": "Uncalibrated (Artificial)",
    "exp3a": "Calibrated (Experiment 3A)",
}

metric_dirs = {
    "exp3a": pl.Path("saves_exp"),
    "artificial": pl.Path("saves_artificial"),
}
out_dir = pl.Path("saves")


metrics = []
for prediction, metric_dir in metric_dirs.items():
    print(f"prediction: {prediction}")
    metric_files = metric_dir.rglob("*_metrics.csv")
    metric_files = sorted(metric_files)
    for metric_file in metric_files:
        feature = metric_file.stem.split("_metrics")[0]
        function = metric_file.parts[2]
        metric = pd.read_csv(metric_file)
        metric["feature"] = feature
        metric["function"] = function
        metric["prediction"] = prediction
        metrics.append(metric)
metric = pd.concat(metrics, ignore_index=True)

metric_agg = metric.groupby(["prediction"])
metric_agg = metric_agg.agg({"r": "mean"})
print(metric_agg)

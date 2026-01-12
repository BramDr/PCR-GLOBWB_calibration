import pathlib as pl

import numpy as np
import pandas as pd
import plotnine as pn

feature_names = {
    "evapotranspiration": "Evapotranspiration",
    "upper_storage_anomaly": "Upper soil moisture anomaly",
    "total_water_thickness_anomaly": "Total water thickness anomaly",
    "snow_water_equivalent_active": "Snow water coverage",
    "discharge_flux": "Discharge",
}
simulation_names = {
    "artificial": "Uncalibrated",
    "exp3a": "Calibrated (Experiment 3A)",
    "exp3b": "Calibrated (Experiment 3B)",
    "exp3c": "Calibrated (Experiment 3C)",
}
metric_names = {
    "kge": "Kling-Gupta Efficiency (KGE)",
    "r": "Pearson's r",
    "alpha": "Standard deviation ratio (α)",
    "beta": "Mean ratio (β)",
}
metric_limits = {
    "kge": (-0, 1),
    "r": (0.5, 1),
    "alpha": (0.5, 2),
    "beta": (0.5, 2),
}


def q25(x):
    return np.percentile(x, 25)


def q75(x):
    return np.percentile(x, 75)


save_dir = pl.Path(".")
out_dir = pl.Path("saves")

performance_files = save_dir.rglob("*_perf.csv")
performance_files = sorted(performance_files)

performances = []

performance_file = performance_files[0]
for performance_file in performance_files:
    feature = performance_file.stem.replace("_perf", "")
    function = performance_file.parent.parent.name
    type = performance_file.parent.parent.parent.parent.name
    performance = pd.read_csv(performance_file)
    performance["type"] = type
    performance["feature"] = feature
    performance["function"] = function
    performances.append(performance)
performance = pd.concat(performances, ignore_index=True)

performance["feature"] = performance["feature"].replace(feature_names)
performance["feature"] = pd.Categorical(
    performance["feature"],
    categories=list(feature_names.values()),
    ordered=True,
)
performance = performance.dropna(subset=["feature"])

performance_agg = performance.groupby(["feature", "type"])
performance_agg = performance_agg.agg(
    {
        "kge": "median",
        "r": "median",
        "alpha": "median",
        "beta": "median",
    }
)
performance_agg = performance_agg.reset_index()

ggplts = []

metric = "kge"
for metric in ["kge", "r", "alpha", "beta"]:

    ggplt = pn.ggplot(data=performance)
    ggplt += pn.stat_ecdf(
        mapping=pn.aes(x=metric, color="type", group="type"),
    )
    ggplt += pn.geom_vline(
        data=performance_agg,
        mapping=pn.aes(xintercept=metric, color="type", group="type"),
        linetype="dashed",
    )
    ggplt += pn.scale_x_continuous(name=metric_names[metric])
    ggplt += pn.scale_y_continuous(name="Cumulative probability")
    ggplt += pn.scale_color_discrete(
        name="Simulation",
        limits=list(simulation_names.keys()),
        labels=list(simulation_names.values()),
    )
    ggplt += pn.facet_wrap("~feature", ncol=1)
    ggplt += pn.coord_cartesian(xlim=metric_limits[metric], ylim=(0, 1))
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        figure_size=(6, 10),
        legend_position="right",
        legend_direction="vertical",
    )
    ggplts.append(ggplt)

plot_out = out_dir / "performance.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
pn.save_as_pdf_pages(ggplts, plot_out)

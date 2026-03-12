import pathlib as pl
import pandas as pd

import plotnine as pn

from figures.utils.mapping import observation_names

metric_dir = pl.Path("saves")
out_dir = pl.Path("saves")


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
features_sorted = metric_agg.index.tolist()

plot_df = metric.copy()
plot_df["feature_lab"] = plot_df["feature"].map(observation_names)
plot_df["feature_lab"] = pd.Categorical(
    plot_df["feature_lab"],
    categories=[observation_names[f] for f in features_sorted],
    ordered=True,
)

plot_df_agg = metric_agg.copy()
plot_df_agg = plot_df_agg.reset_index()
plot_df_agg["feature_lab"] = plot_df_agg["feature"].map(observation_names)
plot_df_agg["feature_lab"] = pd.Categorical(
    plot_df_agg["feature_lab"],
    categories=[observation_names[f] for f in features_sorted],
    ordered=True,
)

ggplt = pn.ggplot()
ggplt += pn.stat_ecdf(data=plot_df, mapping=pn.aes(x="r"))
ggplt += pn.geom_vline(
    data=plot_df_agg,
    mapping=pn.aes(xintercept="r"),
    linetype="dashed",
)
ggplt += pn.facet_wrap("feature_lab", nrow=2)
ggplt += pn.scale_x_continuous(name="Pearson correlation coefficient (r)")
ggplt += pn.scale_y_continuous(name="cumulative density (-)")
ggplt += pn.coord_cartesian(xlim=(0.5, 1.0))
ggplt += pn.ggtitle("Simulation performance")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    figure_size=(8, 4.5),
    legend_position="bottom",
)
# ggplt.show()

plot_out = out_dir / "simulation_surrogate.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

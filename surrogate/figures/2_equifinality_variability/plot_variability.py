import pathlib as pl
import textwrap

import pandas as pd
import plotnine as pn

from figures.utils.mapping import parameter_short_names

out_dir = pl.Path("saves")
columns = {
    "variability": "standard deviation (% of mean)",
    "difference": "difference between repeats (% of true range)",
}
labels = {
    "exp2c": "exp2c, different seeds",
    "exp3c": "exp3c, different seeds",
}

plot_df = pd.read_parquet(out_dir / "variability.parquet").reset_index()
order = plot_df[plot_df["experiment"] == "exp2c"]
order = order.groupby("feature")["variability"].median().sort_values().index
wrapped = {k: textwrap.fill(v, width=14) for k, v in parameter_short_names.items()}
plot_df["feature_lab"] = pd.Categorical(
    plot_df["feature"].map(wrapped),
    categories=[wrapped[k] for k in order],
    ordered=True,
)
present = [k for k in labels if k in set(plot_df["experiment"])]
plot_df["experiment"] = pd.Categorical(
    plot_df["experiment"].map(labels),
    categories=[labels[k] for k in present],
    ordered=True,
)

for column, label in columns.items():
    groups = plot_df.groupby(["feature_lab", "experiment"], observed=True)[column]
    q1, q3 = groups.quantile(0.25), groups.quantile(0.75)
    upper = (q3 + 1.5 * (q3 - q1)).max()

    ggplt = pn.ggplot(data=plot_df)
    ggplt += pn.geom_boxplot(
        mapping=pn.aes(x="feature_lab", y=column, fill="experiment"),
        outlier_shape="",
    )
    ggplt += pn.coord_cartesian(ylim=(0, upper))
    ggplt += pn.scale_y_continuous(name=label)
    ggplt += pn.scale_fill_grey(start=0.85, end=0.35)
    ggplt += pn.ggtitle(
        title="Parameter variability", subtitle="under repeated training"
    )
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        axis_ticks_major_x=pn.element_blank(),
        axis_text_x=pn.element_text(size=8),
        axis_title_x=pn.element_blank(),
        legend_title=pn.element_blank(),
        legend_position="top",
        figure_size=(8, 4.75),
    )
    for suffix in ["pdf", "png"]:
        ggplt.save(out_dir / f"{column}_equifinality.{suffix}", dpi=150)

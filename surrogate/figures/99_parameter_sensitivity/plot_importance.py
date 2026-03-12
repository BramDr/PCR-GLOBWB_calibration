import pathlib as pl

import pandas as pd
import plotnine as pn

from figures.utils.mapping import parameter2_short_names, observation_names

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

importance_file = save_dir / "importance.csv"
importance = pd.read_csv(
    importance_file, index_col=["in_feature", "out_feature"]
)

importance_sel = importance.index.isin(
    parameter2_short_names.keys(),
    level="in_feature",
)
importance = importance.loc[importance_sel]
importance_sel = importance.index.isin(
    observation_names.keys(),
    level="out_feature",
)
importance = importance.loc[importance_sel]
importance = importance.rename(
    mapper={"routing_mannings_n_agg": "routing_mannings_n"},
    level="in_feature",
)

plot_df = importance.copy()
plot_df = plot_df.groupby("in_feature")
plot_df = plot_df.agg({"value": ["mean", "min", "max"]})
plot_df.columns = ["value", "value_min", "value_max"]
plot_df = plot_df.sort_values(by="value", ascending=False)
plot_df = plot_df.reset_index()

sorted_parameter2_short_names = {
    k: parameter2_short_names[k] for k in plot_df["in_feature"]
}

plot_df["in_feature_lab"] = plot_df["in_feature"].map(
    sorted_parameter2_short_names
)
plot_df["in_feature_lab"] = pd.Categorical(
    plot_df["in_feature_lab"],
    categories=list(sorted_parameter2_short_names.values()),
    ordered=True,
)

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_bar(
    mapping=pn.aes(
        x="in_feature_lab",
        y="value",
    ),
    stat="identity",
    fill="grey",
)
ggplt += pn.geom_errorbar(
    mapping=pn.aes(
        x="in_feature_lab",
        ymin="value_min",
        ymax="value_max",
    ),
    width=0.2,
    color="black",
)
ggplt += pn.scale_x_discrete(name="Parameter")
ggplt += pn.scale_y_continuous(name="mean squared error (% of maximum MSE)")
ggplt += pn.ggtitle("Parameter importance")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_ticks_major_x=pn.element_blank(),
    axis_ticks_minor_x=pn.element_blank(),
    axis_text_x=pn.element_text(rotation=45, hjust=1),
    axis_title_x=pn.element_blank(),
    legend_position="none",
    figure_size=(8, 5),
)
# ggplt.show()

plot_out = out_dir / "importance.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(filename=plot_out)

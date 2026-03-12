import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.mapping import (
    parameter_short_names,
    experiment_names,
)


save_dir = pl.Path("saves")
dir_out = pl.Path("saves")

performance_files = save_dir.rglob("performance.csv")
performance_files = sorted(performance_files)

performances = {}
for performance_file in performance_files:
    performance_relative = performance_file.relative_to(save_dir)
    parts = performance_relative.parts
    experiment = parts[0]
    if experiment[3] != "2":
        continue
    performance = pd.read_csv(
        performance_file,
        index_col=["function", "feature", "sample"],
    )
    performances[experiment] = performance
performance = pd.concat(
    performances,
    axis=0,
    names=["experiment", "function", "feature", "sample"],
)

exp = performance.index.get_level_values("experiment")[0]
fun = performance.index.get_level_values("function")[0]
feat = performance.index.get_level_values("feature")[0]
subset = performance.loc[(exp, fun, feat), :]
nrows = len(subset)
for exp in performance.index.get_level_values("experiment").unique():
    for fun in performance.index.get_level_values("function").unique():
        for feat in performance.index.get_level_values("feature").unique():
            subset = performance.loc[(exp, fun, feat), :]
            assert len(subset) == nrows

plot_df = performance
plot_df = plot_df.reset_index()

plot_df_agg = plot_df.agg({"error": "median"})
total_median = plot_df_agg["error"].item()

plot_df_agg = plot_df.groupby(["feature"])
plot_df_agg = plot_df_agg.agg({"error": "median"})
plot_df_agg = plot_df_agg.sort_values(by="error", ascending=True)
sorted_features = plot_df_agg.index

plot_df["feature_lab"] = plot_df["feature"].map(parameter_short_names)
plot_df["feature_lab"] = pd.Categorical(
    plot_df["feature_lab"],
    categories=[parameter_short_names[k] for k in sorted_features] + [" "],
    ordered=True,
)

plot_df["experiment_lab"] = plot_df["experiment"].map(experiment_names)
plot_df["experiment_lab"] = pd.Categorical(
    plot_df["experiment_lab"],
    categories=[experiment_names[k] for k in plot_df["experiment"].unique()],
    ordered=True,
)

plot_df["facet"] = "By parameter"
plot_df["facet"] = pd.Categorical(
    plot_df["facet"],
    categories=["Overall", "By parameter"],
    ordered=True,
)

plot_df_overall = plot_df.copy()
plot_df_overall.loc[:, "feature_lab"] = " "
plot_df_overall.loc[:, "facet"] = "Overall"
plot_df = pd.concat([plot_df, plot_df_overall], axis=0)

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_boxplot(
    mapping=pn.aes(
        x="feature_lab",
        y="error",
        fill="experiment_lab",
    ),
    outlier_shape="",
)
ggplt += pn.geom_hline(
    yintercept=total_median,
    linetype="dashed",
)
ggplt += pn.scale_x_discrete(name="Parameter")
ggplt += pn.scale_y_continuous(name="absolute error (% of min-max range)")
ggplt += pn.scale_fill_grey(
    name="Experiment",
    start=0.7,
    end=0.3,
)
ggplt += pn.facet_grid(
    cols="facet",
    scales="free_x",
    space={
        "x": [1, 8],
        "y": [1],
    },
)
ggplt += pn.ggtitle(title="Transfer performance")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_ticks_major_x=pn.element_blank(),
    axis_ticks_minor_x=pn.element_blank(),
    axis_text_x=pn.element_text(rotation=30, hjust=1),
    axis_title_x=pn.element_blank(),
    legend_title=pn.element_blank(),
    legend_position="bottom",
    figure_size=(8, 4.75),
)
# ggplt.show()

plot_out = dir_out / "parameters_exp2.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

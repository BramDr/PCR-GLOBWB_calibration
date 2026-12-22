import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.mapping import (
    experiment_primary_names,
    experiment_secondary_names,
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
    if experiment[3] == "1":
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

plot_df["experiment_primary_lab"] = plot_df["experiment"].map(
    experiment_primary_names
)
plot_df["experiment_primary_lab"] = pd.Categorical(
    plot_df["experiment_primary_lab"],
    categories=[
        "Experiment 2",
        "Experiment 3",
    ],
    ordered=True,
)

plot_df["experiment_secondary_lab"] = plot_df["experiment"].map(
    experiment_secondary_names
)
plot_df["experiment_secondary_lab"] = pd.Categorical(
    plot_df["experiment_secondary_lab"],
    categories=["A", "B", "C", "D"],
    ordered=True,
)

plot_df_agg = plot_df.groupby("experiment_primary_lab").agg(
    {"error": "median"}
)
plot_df_agg = plot_df_agg.reset_index()

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_boxplot(
    mapping=pn.aes(x="experiment", y="error", fill="experiment_secondary_lab"),
    outlier_shape="",
)
ggplt += pn.geom_hline(
    data=plot_df_agg,
    mapping=pn.aes(yintercept="error"),
    linetype="dashed",
)
ggplt += pn.scale_x_discrete(name="Experiment")
ggplt += pn.scale_y_continuous(name="absolute error (% of min-max range)")
ggplt += pn.scale_fill_grey(
    name="Experiment",
    start=0.7,
    end=0.3,
)
ggplt += pn.facet_wrap(
    facets="experiment_primary_lab",
    scales="free",
)
ggplt += pn.ggtitle(title="Transfer performance")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_ticks_major_x=pn.element_blank(),
    axis_ticks_minor_x=pn.element_blank(),
    axis_text_x=pn.element_blank(),
    axis_title_x=pn.element_blank(),
    legend_title=pn.element_blank(),
    legend_position="bottom",
    figure_size=(8, 3.75),
)
# ggplt.show()

plot_out = dir_out / "overall_exp2_exp3.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

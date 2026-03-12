import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.mapping import parameter_short_names


save_dir = pl.Path("saves")
dir_out = pl.Path("saves")

variability_files = save_dir.rglob("variability.csv")
variability_files = sorted(variability_files)

variabilities = {}
for variability_file in variability_files:
    variability_relative = variability_file.relative_to(save_dir)
    parts = variability_relative.parts
    experiment = parts[0]
    experiment = experiment.replace("_equifinality", "")
    if experiment.endswith("b"):
        continue
    variability = pd.read_csv(
        variability_file,
        index_col=["function", "feature", "sample"],
    )
    variabilities[experiment] = variability
variability = pd.concat(
    variabilities,
    axis=0,
    names=["experiment", "function", "feature", "sample"],
)

exp = variability.index.get_level_values("experiment")[0]
fun = variability.index.get_level_values("function")[0]
feat = variability.index.get_level_values("feature")[0]
subset = variability.loc[(exp, fun, feat), :]
nrows = len(subset)
for exp in variability.index.get_level_values("experiment").unique():
    for fun in variability.index.get_level_values("function").unique():
        for feat in variability.index.get_level_values("feature").unique():
            subset = variability.loc[(exp, fun, feat), :]
            assert len(subset) == nrows

plot_df = variability
plot_df = plot_df.reset_index()

plot_df_agg = plot_df.groupby(["feature"])
plot_df_agg = plot_df_agg.agg({"variability": "median"})
plot_df_agg = plot_df_agg.sort_values(by="variability", ascending=True)
sorted_features = plot_df_agg.index

plot_df["feature_lab"] = plot_df["feature"].map(parameter_short_names)
plot_df["feature_lab"] = pd.Categorical(
    plot_df["feature_lab"],
    categories=[parameter_short_names[k] for k in sorted_features],
    ordered=True,
)

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_boxplot(
    mapping=pn.aes(
        x="feature_lab",
        y="variability",
        fill="experiment",
    ),
    outlier_shape="",
)
ggplt += pn.scale_x_discrete(name="Parameter")
ggplt += pn.scale_y_continuous(name="standard deviation (% of mean)")
ggplt += pn.scale_fill_grey(
    name="Experiment",
    start=0.7,
    end=0.3,
)
ggplt += pn.ggtitle(
    title="Parameter variability",
    subtitle="under repeated training",
)
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_ticks_major_x=pn.element_blank(),
    axis_ticks_minor_x=pn.element_blank(),
    axis_text_x=pn.element_text(rotation=30, hjust=1),
    axis_title_x=pn.element_blank(),
    legend_title=pn.element_blank(),
    legend_position="none",
    figure_size=(8, 4.25),
)
# ggplt.show()

plot_out = dir_out / "variability_equifinality.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.replace_column_names import replace_column_names


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


save_dir = pl.Path(".")
dir_out = pl.Path("saves")

# uncertainty_groupbys = {
#     "function": ["function"],
# }
# uncertainty_xs = {
#     "function": [0.8, 1.2],
#     # "function": [1.0],
# }

performance_files = save_dir.rglob("performance*.csv")
performance_files = sorted(performance_files)

performances = []
for performance_file in performance_files:
    experiment = performance_file.stem.split("_")[-1]
    performance = pd.read_csv(performance_file)
    performance["experiment"] = experiment
    performances.append(performance)
performance = pd.concat(performances)

# uncertainties = []
# for name, groupby in uncertainty_groupbys.items():
#     x = uncertainty_xs[name]
#     uncertainty = performance
#     uncertainty = uncertainty.groupby(groupby + ["experiment"])
#     uncertainty = uncertainty.agg({"error": "median"})
#     uncertainty = uncertainty.groupby(["experiment"])
#     uncertainty = uncertainty.agg({"error": ["mean", "std"]})
#     uncertainty.columns = ["mean", "std"]
#     uncertainty["std_min"] = uncertainty["mean"] - uncertainty["std"]
#     uncertainty["std_max"] = uncertainty["mean"] + uncertainty["std"]
#     uncertainty["uncertainty"] = name
#     uncertainty["x"] = x
#     uncertainties.append(uncertainty)
# uncertainty = pd.concat(uncertainties)
# uncertainty["facet"] = "total"

total_performance = performance.copy()
total_performance["function"] = "None"
total_performance["facet"] = "total"
subset_performance = performance.copy()
subset_performance["facet"] = "function"
plot_df = pd.concat([total_performance, subset_performance])

plot_df = replace_column_names(plot_df)
# uncertainty = replace_column_names(uncertainty)

ggplt = pn.ggplot()
ggplt += pn.geom_boxplot(
    data=plot_df,
    mapping=pn.aes(x="function", y="error", fill="experiment"),
    outlier_shape="",
)
ggplt += pn.facet_grid("~facet", scales="free_x", space={"x": [1, 3], "y": [1]})
# ggplt += pn.geom_errorbar(
#     data=uncertainty,
#     mapping=pn.aes(
#         x="x",
#         y="mean",
#         ymin="std_min",
#         ymax="std_max",
#         color="uncertainty",
#     ),
#     width=0.20,
# )
# ggplt += pn.geom_hline(
#     yintercept=performance["error"].median(), linetype="dashed", color="black"
# )
ggplt += pn.scale_x_discrete(name="Transfer function form")
ggplt += pn.scale_y_continuous(name="error (% of mean)")
# ggplt += pn.scale_color_brewer(name="Uncertainty", type="qual", palette="Set1")
ggplt += pn.scale_fill_grey(name="Experiment", start=0.8, end=0.4)
ggplt += pn.coord_cartesian(ylim=(0, 15))
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_ticks_major_x=pn.element_blank(),
    axis_ticks_minor_x=pn.element_blank(),
    axis_text_x=pn.element_text(rotation=30, hjust=1),
    axis_title_x=pn.element_blank(),
    legend_position="right",
    figure_size=(8, 4),
)
# print(ggplt)

plot_out = dir_out / "performance.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

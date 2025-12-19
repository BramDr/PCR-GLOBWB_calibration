import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.replace_column_names import replace_column_names


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


performance_file = pl.Path("saves/performance.csv")
dir_out = pl.Path("saves")

performance = pd.read_csv(performance_file)

total_performance = performance.copy()
total_performance["function"] = "None"
total_performance["feature"] = "None"
total_performance["facet"] = "total"

ggplts = []

subset_performance = performance.copy()
subset_performance["facet"] = "function"

plot_df = pd.concat([total_performance, subset_performance])
plot_df = replace_column_names(plot_df)

ggplt = pn.ggplot()
ggplt += pn.geom_boxplot(
    data=plot_df,
    mapping=pn.aes(x="function", y="error", fill="experiment"),
    outlier_shape="",
)
ggplt += pn.facet_grid(
    "~facet",
    scales="free_x",
    space={
        "x": [1, 3],
        "y": [1],
    },
)
ggplt += pn.scale_x_discrete(name="Transfer function form")
ggplt += pn.scale_y_continuous(name="error (% of min-max range)")
ggplt += pn.scale_fill_grey(name="Experiment", start=0.8, end=0.4)
ggplt += pn.coord_cartesian(ylim=(0, 2.5))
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
ggplts.append(ggplt)

subset_performance = performance.copy()
subset_performance["facet"] = "feature"

plot_df = pd.concat([total_performance, subset_performance])
plot_df = replace_column_names(plot_df)

ggplt = pn.ggplot()
ggplt += pn.geom_boxplot(
    data=plot_df,
    mapping=pn.aes(x="feature", y="error", fill="experiment"),
    outlier_shape="",
)
ggplt += pn.facet_grid(
    "~facet",
    scales="free_x",
    space={
        "x": [1, 3],
        "y": [1],
    },
)
ggplt += pn.scale_x_discrete(name="Calibration parameter")
ggplt += pn.scale_y_continuous(name="error (% of min-max range)")
ggplt += pn.scale_fill_grey(name="Experiment", start=0.8, end=0.4)
ggplt += pn.coord_cartesian(ylim=(0, 2.5))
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
ggplts.append(ggplt)

plot_out = dir_out / "performance.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
pn.save_as_pdf_pages(ggplts, plot_out)

import pathlib as pl
import pandas as pd
import plotnine as pn

save_dir = pl.Path("saves")
dir_out = pl.Path("saves")

performance_files = save_dir.rglob("performance.csv")
performance_files = sorted(performance_files)

performances = {}
for performance_file in performance_files:
    performance_relative = performance_file.relative_to(save_dir)
    parts = performance_relative.parts
    experiment = parts[0]
    experiment = experiment.replace("_perturbed", "")
    performance = pd.read_csv(
        performance_file,
        index_col=["function", "perturbation", "feature", "sample"],
    )
    performances[experiment] = performance
performance = pd.concat(
    performances,
    axis=0,
    names=["experiment", "function", "perturbation", "feature", "sample"],
)

exp = performance.index.get_level_values("experiment")[0]
fun = performance.index.get_level_values("function")[0]
feat = performance.index.get_level_values("feature")[0]
pert = performance.index.get_level_values("perturbation")[0]
subset = performance.loc[(exp, fun, pert, feat), :]
nrows = len(subset)
for exp in performance.index.get_level_values("experiment").unique():
    for fun in performance.index.get_level_values("function").unique():
        for pert in performance.index.get_level_values("perturbation").unique():
            for feat in performance.index.get_level_values("feature").unique():
                subset = performance.loc[(exp, fun, pert, feat), :]
                assert len(subset) == nrows

plot_df = performance
plot_df = plot_df.reset_index()

# Factors 0 and 1 are the unperturbed experiments 2A and 3A
perturbation_labs = {0.0: "0% (Exp. 2A)", 1.0: "100% (Exp. 3A)"}
perturbations = sorted(plot_df["perturbation"].unique())
categories = [perturbation_labs.get(f, f"{f * 100:.0f}%") for f in perturbations]
plot_df["perturbation_lab"] = [
    perturbation_labs.get(f, f"{f * 100:.0f}%") for f in plot_df["perturbation"]
]
plot_df["perturbation_lab"] = pd.Categorical(
    plot_df["perturbation_lab"],
    categories=categories,
    ordered=True,
)

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_boxplot(
    mapping=pn.aes(
        x="perturbation_lab",
        y="error",
        fill="experiment",
    ),
    outlier_shape="",
)
ggplt += pn.scale_x_discrete(name="Perturbation factor")
ggplt += pn.scale_y_continuous(name="absolute error (% of min-max range)")
ggplt += pn.scale_fill_grey(
    name="Experiment",
    start=0.7,
    end=0.3,
)
ggplt += pn.ggtitle(
    title="Transfer performance",
    subtitle="under perturbed observations",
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
    figure_size=(8, 3.75),
)
# ggplt.show()

plot_out = dir_out / "perturbation_scaling.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

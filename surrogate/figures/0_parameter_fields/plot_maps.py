import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.mapping import parameter_names, experiment_names

save_dir = pl.Path("saves")
dir_out = pl.Path("saves")

maps_files = save_dir.rglob("maps.csv")
maps_files = sorted(maps_files)

mapss = {}
for maps_file in maps_files:
    map_relative = maps_file.relative_to(save_dir)
    parts = map_relative.parts
    feature = parts[0]
    if not feature in ["degreeDayFactor", "manningsN"]:
        continue
    maps = pd.read_csv(
        maps_file,
        index_col=["experiment", "lat", "lon"],
    )
    mapss[feature] = maps
maps = pd.concat(
    mapss,
    axis=0,
    names=["feature", "experiment", "lat", "lon"],
)

exp = maps.index.get_level_values("experiment")[0]
feat = maps.index.get_level_values("feature")[0]
subset = maps.loc[(feat, exp), :]
nrows = len(subset)
for exp in maps.index.get_level_values("experiment").unique():
    for feat in maps.index.get_level_values("feature").unique():
        subset = maps.loc[(feat, exp), :]
        assert len(subset) == nrows

plot_df = maps
plot_df = plot_df.reset_index()

experiment_names = experiment_names.copy()
experiment_names = {"synthetic": "Synthetic", **experiment_names}
plot_df["experiment_lab"] = plot_df["experiment"].map(experiment_names)
plot_df["experiment_lab"] = pd.Categorical(
    plot_df["experiment_lab"],
    categories=list(experiment_names.values()),
    ordered=True,
)

plot_df["feature_lab"] = plot_df["feature"].map(parameter_names)
plot_df["feature_lab"] = pd.Categorical(
    plot_df["feature_lab"],
    categories=list(parameter_names.values()),
    ordered=True,
)

ggplt = pn.ggplot(data=plot_df)
ggplt += pn.geom_raster(
    mapping=pn.aes(
        x="lon",
        y="lat",
        fill="value",
    ),
)
ggplt += pn.facet_grid("experiment_lab~feature_lab")
# ggplt += pn.facet_grid("feature_lab~experiment_lab")
ggplt += pn.scale_x_continuous(name="Longitude (degrees east)")
ggplt += pn.scale_y_continuous(name="Latitude (degrees north)")
ggplt += pn.scale_fill_distiller(
    type="div",
    palette="Spectral",
    name="Value (min-max normalized)",
    limits=(0, 1),
)
ggplt += pn.coord_cartesian(xlim=(-180, 180), ylim=(-60, 80))
ggplt += pn.ggtitle(title="Parameter fields")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    axis_text=pn.element_blank(),
    axis_title=pn.element_blank(),
    axis_ticks=pn.element_blank(),
    legend_position="bottom",
    figure_size=(10, 8),
)
# ggplt.show()

plot_out = dir_out / "parameter_fields.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out, dpi=300)

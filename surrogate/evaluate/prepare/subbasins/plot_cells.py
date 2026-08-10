import pathlib as pl

import pandas as pd
import geopandas as gpd
import plotnine as pn

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
input_dir = pl.Path("input")
out_dir = pl.Path("saves")

coastlines_file = input_dir / "ne_110m_coastline" / "ne_110m_coastline.shp"
coastlines_df = gpd.read_file(coastlines_file)

stations_file = prepare_dir / "stations.parquet"
stations_df = pd.read_parquet(stations_file)

subsets = stations_df["subset"].unique()

cells_dfs = []
for subset in subsets:
    prepare_subset_dir = prepare_dir / subset
    cells_file = prepare_subset_dir / f"cells.parquet"
    cells_df = pd.read_parquet(cells_file)
    cells_dfs.append(cells_df)
cells_df = pd.concat(cells_dfs, ignore_index=True)

stations_df = stations_df.loc[stations_df["subset"] != "test"]
cells_df = cells_df.loc[cells_df["subset"] != "test"]

ggplt = pn.ggplot()
ggplt += pn.geom_map(
    data=coastlines_df,
    color="grey",
    size=0.1,
)
ggplt += pn.geom_tile(
    pn.aes(x="lon", y="lat", fill="subset"),
    color="none",
    data=cells_df,
)
ggplt += pn.geom_point(
    pn.aes(x="long", y="lat"),
    data=stations_df,
    shape=".",
    size=0.1,
)
ggplt += pn.coord_fixed(ylim=(-55, 80))
ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
ggplt += pn.scale_fill_discrete(
    name=" ",
    limits=["train", "validate"],
    labels=["Training", "Validation"],
)
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    figure_size=(10, 4),
    dpi=300
)

plot_out = out_dir / "cells.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

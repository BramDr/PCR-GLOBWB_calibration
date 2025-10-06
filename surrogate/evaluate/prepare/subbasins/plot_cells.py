import pathlib as pl

import pandas as pd
import plotnine as pn

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
out_dir = pl.Path("saves")

stations_file = prepare_dir / "stations.parquet"
stations = pd.read_parquet(stations_file)

subsets = stations["subset"].unique()
subsets = sorted(subsets)

cells_list = []

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    prepare_subset_dir = prepare_dir / subset
    out_subset_dir = out_dir / subset

    cells_file = prepare_subset_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)
    cells_list.append(cells)
cells = pd.concat(cells_list)

ggplt = pn.ggplot()
ggplt += pn.geom_tile(
    data=cells,
    mapping=pn.aes(x="lon", y="lat", fill="subset"),
    raster=True,
    alpha=0.5,
)
ggplt += pn.geom_point(
    data=stations,
    mapping=pn.aes(x="long", y="lat", color="subset"),
    size=0.05,
)
ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
ggplt += pn.scale_fill_discrete(name="subset")
ggplt += pn.scale_color_discrete(name="subset")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
)

plot_out = out_dir / f"cells.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out, dpi=300)

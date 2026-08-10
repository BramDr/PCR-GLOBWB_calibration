import pathlib as pl

import pandas as pd
import geopandas as gpd
import plotnine as pn

prepare_dir = pl.Path("../../../prepare/worldwide/saves")
input_dir = pl.Path("input")
out_dir = pl.Path("saves")

coastlines_file = input_dir / "ne_110m_coastline" / "ne_110m_coastline.shp"
coastlines_df = gpd.read_file(coastlines_file)

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ggplt = pn.ggplot()
ggplt += pn.geom_map(
    data=coastlines_df,
    color="grey",
    size=0.1,
)
ggplt += pn.geom_tile(
    pn.aes(x="lon", y="lat", fill="subset"),
    color="none",
    data=cells,
)
ggplt += pn.coord_fixed(ylim=(-55, 80))
ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
ggplt += pn.scale_fill_discrete(
    name=" ",
    limits=["train", "validate", "test"],
    labels=["Training", "Validation", "Testing"],
)
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
    figure_size=(10, 4),
    dpi=300,
)

plot_out = out_dir / "cells.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

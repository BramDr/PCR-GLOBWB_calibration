import pathlib as pl

import pandas as pd
import plotnine as pn

prepare_dir = pl.Path("../../../prepare/landsurface/saves")
out_dir = pl.Path("saves")

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ggplt = pn.ggplot(data=cells)
ggplt += pn.geom_point(
    mapping=pn.aes(x="lon", y="lat", color="subset"), size=0.05
)
ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
ggplt += pn.scale_fill_discrete(name="subset")
ggplt += pn.theme(
    panel_background=pn.element_blank(),
    panel_grid_major=pn.element_blank(),
    panel_grid_minor=pn.element_blank(),
)

plot_out = out_dir / f"cells.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
ggplt.save(plot_out)

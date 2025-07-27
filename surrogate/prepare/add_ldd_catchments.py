import pathlib as pl

import pandas as pd
import pcraster as pcr

input_dir = pl.Path("input")
save_dir = pl.Path("saves")

cells_file = save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = save_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

ldd_map_file = input_dir / "ldd.map"
pcr.setclone(str(ldd_map_file))
ldd_map = pcr.readmap(str(ldd_map_file))

pits_map = pcr.pit(ldd_map)
catchments_map = pcr.catchment(ldd_map, pits_map)
catchments = pcr.pcr2numpy(catchments_map, -1)

ldd["catchment"] = catchments[cells["global_y"], cells["global_x"]]

ldd = ldd.astype({"catchment": "int64"})

ldd.to_parquet(ldd_file)

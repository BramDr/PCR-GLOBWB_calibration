import pathlib as pl

import pandas as pd
import numpy as np
import pcraster as pcr

input_dir = pl.Path("input")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

cells_file = save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = input_dir / "ldd.map"
pcr.setclone(str(ldd_file))
ldd = pcr.readmap(str(ldd_file))

nrRows = pcr.clone().nrRows()
nrCols = pcr.clone().nrCols()

ids = np.zeros((nrRows, nrCols), dtype=np.int64) - 1
ids[cells["global_y"], cells["global_x"]] = cells.index
ids = pcr.numpy2pcr(dataType=pcr.Nominal, array=ids, mv=-1)

downstream = pcr.downstream(ldd, ids)
downstream = pcr.pcr2numpy(map=downstream, mv=-1)
downstream = downstream[cells["global_y"], cells["global_x"]]

ldd_df = {"downstream": downstream}
ldd_df = pd.DataFrame(ldd_df, index=cells.index)
ldd_df["pit"] = ldd_df.index == ldd_df["downstream"]

ldd_df = ldd_df.astype({"downstream": "int64", "pit": "bool"})

ldd_out = out_dir / "ldd.parquet"
ldd_out.parent.mkdir(parents=True, exist_ok=True)
ldd_df.to_parquet(ldd_out)

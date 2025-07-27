import pathlib as pl

import pandas as pd

base_dir = pl.Path("../saves")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
seed = 19920223

base_fraction = 1 / 128
test_fraction = 1 / 3
validate_fraction = 1 / 4

ldd_file = base_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

cells_file = save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd = ldd.loc[cells.index]

ldd_out = out_dir / "ldd.parquet"
ldd_out.parent.mkdir(parents=True, exist_ok=True)
ldd.to_parquet(ldd_out)

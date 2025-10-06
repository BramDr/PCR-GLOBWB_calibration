import pathlib as pl

import pandas as pd

prepare_dir = pl.Path("../../../prepare/worldwide/saves")
out_dir = pl.Path("saves")

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

cells.groupby("subset").size()

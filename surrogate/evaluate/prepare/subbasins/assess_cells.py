import pathlib as pl

import pandas as pd

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
out_dir = pl.Path("saves")

stations_file = prepare_dir / "stations.parquet"
stations = pd.read_parquet(stations_file)

stations.groupby("subset").size()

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

cells.groupby("subset").size()

cells.groupby("subset").agg({"station": "nunique"})

cell_size = cells.groupby(["subset", "station"]).agg({"order": "count"})
cell_size = cell_size.sort_values(by=["subset", "order"])
for subset in cell_size.index.get_level_values("subset").unique():
    print(f"subset: {subset}")
    print(cell_size.loc[subset].iloc[[0, -1]])
cell_size.groupby("subset").agg({"order": ["mean", "std", "min", "max"]})

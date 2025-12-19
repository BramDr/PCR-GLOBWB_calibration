import pathlib as pl
import pandas as pd
import numpy as np

from prepare.utils.get_id_sequence import get_id_sequence

base_dir = pl.Path("../saves")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

cells_file = base_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = base_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

stations_file = save_dir / "stations.parquet"
stations = pd.read_parquet(stations_file)

subsets = stations["subset"].unique()
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    out_subset_dir = out_dir / subset

    subset_stations = stations.loc[stations["subset"] == subset]
    print("stations size:", subset_stations.index.size)

    subset_cells = []

    station = subset_stations.index[0]
    for station in subset_stations.index:

        cell_id = subset_stations.at[station, "corrected_id"]
        catchment = ldd.at[cell_id, "catchment"]
        catchment_ldd = ldd.loc[ldd["catchment"] == catchment]

        station_sequence = get_id_sequence(index=cell_id, ldd=catchment_ldd)

        station_cells = []

        for order, indices in enumerate(reversed(station_sequence)):
            order_cells = cells.loc[indices].copy()
            order_cells["order"] = order
            station_cells.append(order_cells)

        station_cells = pd.concat(station_cells)
        station_cells["station"] = station
        subset_cells.append(station_cells)

    subset_cells = pd.concat(subset_cells)
    subset_cells["subset"] = subset
    subset_cells = subset_cells.sort_index()

    print("cells size:", subset_cells.index.size)

    subset_cells = subset_cells.astype(
        {"subset": "category", "station": "category", "order": "int32"}
    )

    subset_cells_out = out_subset_dir / f"cells.parquet"
    subset_cells_out.parent.mkdir(parents=True, exist_ok=True)
    subset_cells.to_parquet(subset_cells_out)

    subset_ldd = ldd.loc[subset_cells.index.unique()].copy()
    subset_ldd = subset_ldd.sort_index()

    subset_ldd_out = out_subset_dir / f"ldd.parquet"
    subset_ldd_out.parent.mkdir(parents=True, exist_ok=True)
    subset_ldd.to_parquet(subset_ldd_out)

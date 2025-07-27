import pathlib as pl
import pandas as pd
import xarray as xr
import numpy as np
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
lai_dir = pl.Path("../../../transfer_data/landcover/gmmlaic")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "landcover"]
name_features = sector_features.loc[sector_features["name"] == "lai"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

lai_file = lai_dir / f"LAI_mean_monthly_1981-2015.nc4"
with xr.open_dataset(lai_file) as lai_ds:
    lats = lai_ds["lat"].values
    lons = lai_ds["lon"].values

ys = calculate_coordinate_mapping(cells.lat.values, lats)
xs = calculate_coordinate_mapping(cells.lon.values, lons)

with xr.open_dataset(lai_file) as lai_ds:
    lai = lai_ds["LAI"]

lai_cells = lai.values[:, ys, xs]
lai_cells[np.isnan(lai_cells)] = 0

statistic = name_features["temporal"].iloc[0]
for statistic in name_features["temporal"]:
    print(f"statistic: {statistic}")

    statistic_feature = name_features.loc[
        name_features["temporal"] == statistic
    ]

    feature = statistic_feature["feature"].iloc[0]
    array_out = out_dataset_dir / f"{feature}.npy"
    meta_out = out_dataset_dir / f"{feature}_meta.json"
    if array_out.exists() and meta_out.exists():
        print(f"array_out and meta_out exists: {array_out} and {meta_out}")
        continue

    if statistic == "avg":
        lai_statistic = np.mean(lai_cells, axis=0)
    elif statistic == "std":
        lai_statistic = np.std(lai_cells, axis=0)
    else:
        raise ValueError(f"unknown statistic: {statistic}")

    lai_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, lai_statistic)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(lai_meta, f, default=str, indent=4)

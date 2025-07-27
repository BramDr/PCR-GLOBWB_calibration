import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
thickness_dir = pl.Path("../../../transfer_data/lithology/pcrglobwb")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
thickness_variable_names = {"avg": "average", "std": "standard_deviation"}

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "lithology"]
name_features = sector_features.loc[sector_features["name"] == "thickness"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

thickness_file = thickness_dir / "sedimentary_basin_05_arcmin.nc"
with xr.open_dataset(thickness_file) as thickness_ds:
    lats = thickness_ds["lat"].values
    lons = thickness_ds["lon"].values

# cell mapping from lat/lon to x/y
ys = calculate_coordinate_mapping(cells.lat.values, lats)
xs = calculate_coordinate_mapping(cells.lon.values, lons)

statistic = name_features["spatial"].iloc[0]
for statistic in name_features["spatial"]:
    print(f"statistic: {statistic}")

    statistic_feature = name_features.loc[
        name_features["spatial"] == statistic
    ]

    feature = statistic_feature["feature"].iloc[0]
    array_out = out_dataset_dir / f"{feature}.npy"
    meta_out = out_dataset_dir / f"{feature}_meta.json"
    if array_out.exists() and meta_out.exists():
        print(f"array_out and meta_out exists: {array_out} and {meta_out}")
        continue

    variable_name = thickness_variable_names[statistic]
    with xr.open_dataset(thickness_file) as thickness_ds:
        thickness = thickness_ds[variable_name]

    thickness_cells = thickness.values[ys, xs]

    thickness_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, thickness_cells)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(thickness_meta, f, default=str, indent=4)

import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
elev_dir = pl.Path("../../../transfer_data/topography/pcrglobwb")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
elev_variable_names = {"avg": "dem_average", "std": "dem_standard_deviation"}

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "topography"]
name_features = sector_features.loc[sector_features["name"] == "elevation"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

elev_file = elev_dir / "topography_parameters_5_arcmin_october_2015.nc"
with xr.open_dataset(elev_file) as elev_ds:
    lats = elev_ds["lat"].values
    lons = elev_ds["lon"].values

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

    variable_name = elev_variable_names[statistic]
    with xr.open_dataset(elev_file) as elev_ds:
        elev = elev_ds[variable_name]

    elev_cells = elev.values[ys, xs]

    elev_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, elev_cells)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(elev_meta, f, default=str, indent=4)

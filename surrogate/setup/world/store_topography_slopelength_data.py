import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
slope_dir = pl.Path("../../../transfer_data/topography/pcrglobwb")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "topography"]
name_features = sector_features.loc[sector_features["name"] == "slopelength"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

slope_file = slope_dir / "topography_parameters_5_arcmin_october_2015.nc"
with xr.open_dataset(slope_file) as slope_ds:
    lats = slope_ds["lat"].values
    lons = slope_ds["lon"].values

# cell mapping from lat/lon to x/y
ys = calculate_coordinate_mapping(cells.lat.values, lats)
xs = calculate_coordinate_mapping(cells.lon.values, lons)

feature = name_features["feature"].iloc[0]
array_out = out_dataset_dir / f"{feature}.npy"
meta_out = out_dataset_dir / f"{feature}_meta.json"
# if array_out.exists() and meta_out.exists():
#     print(f'array_out and meta_out exists: {array_out} and {meta_out}')
#     exit()

with xr.open_dataset(slope_file) as slope_ds:
    slope = slope_ds["slopeLength"]

slope_cells = slope.values[ys, xs]

slope_meta = {"samples": cells.index.values.tolist()}

array_out.parent.mkdir(parents=True, exist_ok=True)
np.save(array_out, slope_cells)
meta_out.parent.mkdir(parents=True, exist_ok=True)
with open(meta_out, "w") as f:
    json.dump(slope_meta, f, default=str, indent=4)

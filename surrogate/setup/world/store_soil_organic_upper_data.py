import pathlib as pl
import pandas as pd
import xarray as xr
import numpy as np
import json

prepare_dir = pl.Path("../../prepare/saves")
soil_dir = pl.Path("../../../transfer_data/soil/soilgrids")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
resolution = 5 / 60
name = "organic"
postfix = "upper"
nsplits = 5

soil_file_names = {"clay": "CLYPPT", "sand": "SNDPPT", "organic": "ORCDRC"}
soil_layers = {"upper": [1, 2, 3], "lower": [4, 5, 6]}
soil_depths = [0.05, 0.10, 0.15, 0.3, 0.4, 1]

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

postfix_features = features.loc[features["postfix"] == postfix]
sector_features = postfix_features.loc[postfix_features["sector"] == "soil"]
name_features = sector_features.loc[sector_features["name"] == name]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

file_name = soil_file_names[name]
layers = soil_layers[postfix]

layer = layers[0]
soil_file = soil_dir / f"{file_name}_l{layer}_0.002.nc"
with xr.open_dataarray(soil_file) as soil:
    lats = soil.latitude.values

split_lats = np.array_split(lats, nsplits)
split_lat_slices = [slice(l[0], l[-1]) for l in split_lats]

soils = []

lat_slice = split_lat_slices[0]
for lat_slice in split_lat_slices:
    print(f"lat_slice: {lat_slice}")

    layer = layers[0]
    soil_file = soil_dir / f"{file_name}_l{layer}_0.002.nc"
    with xr.open_dataarray(soil_file) as soil:
        soil = soil.sel(latitude=lat_slice)
        soil_dims = soil.dims
        soil_coords = soil.coords
        total_soil = np.zeros(soil.shape, dtype=np.float16)
        total_depth = np.zeros(soil.shape, dtype=np.float16)

    l, layer = next(enumerate(layers))
    for l, layer in enumerate(layers):
        print(f"layer: {layer}")

        depth = soil_depths[l]

        soil_file = soil_dir / f"{file_name}_l{layer}_0.002.nc"
        with xr.open_dataarray(soil_file) as soil:
            soil = soil.sel(latitude=lat_slice)
            soil = soil.values

        mask = ~np.isnan(soil)
        mask = mask & (soil >= 0)
        if "ORCDRC" in soil_file.stem:
            mask = mask & (soil < 1000)
        else:
            mask = mask & (soil < 100)

        total_soil[mask] += soil[mask] * depth
        total_depth[mask] += depth
        del soil

    soil = np.where(total_depth > 0, total_soil / total_depth, np.nan)
    del total_soil
    del total_depth

    soil = xr.DataArray(soil, dims=soil_dims, coords=soil_coords)
    soils.append(soil)
    del soil

soil = xr.concat(soils, dim="latitude")
del soils

soil_statistics = {s: [] for s in name_features["spatial"]}

i, (index, row) = next(enumerate(cells.iterrows()))
for i, (index, row) in enumerate(cells.iterrows()):
    if i % 100000 == 0:
        print(f"cell {i} out of {len(cells)}")

    lon = row["lon"]
    lat = row["lat"]
    soil_cell = soil.sel(
        latitude=slice(lat + resolution / 2, lat - resolution / 2),
        longitude=slice(lon - resolution / 2, lon + resolution / 2),
    )
    soil_cell = soil_cell.values

    statistic = name_features["spatial"].iloc[0]
    for statistic in name_features["spatial"]:
        if statistic == "avg":
            soil_cell_statistic = np.nanmean(
                soil_cell, dtype=np.float32
            ).item()
        elif statistic == "std":
            soil_cell_statistic = np.nanstd(soil_cell, dtype=np.float32).item()
        else:
            raise ValueError(f"unknown statistic: {statistic}")

        soil_statistics[statistic].append(soil_cell_statistic)

soil_statistics = {
    s: np.array(soil_statistics[s], dtype=np.float32)
    for s in soil_statistics.keys()
}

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

    soil_statistic = soil_statistics[statistic]
    soil_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, soil_statistic)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(soil_meta, f, default=str, indent=4)

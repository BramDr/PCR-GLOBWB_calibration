import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
meteo_dir = pl.Path("../../../transfer_data/meteo/erai")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
meteo_file_names = {
    "precipitation": "erai_precipitation_cru_era-interim_1979_to_2010_ymonmean",
    "temperature": "erai_temperature_cru_era-interim_1979_to_2010_ymonmean",
}

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "meteo"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

name = sector_features["name"].iloc[0]
for name in sector_features["name"].unique():
    print(f"name: {name}")

    name_features = sector_features.loc[sector_features["name"] == name]

    all_existing = True
    for statistic in name_features["temporal"]:
        statistic_feature = name_features.loc[
            name_features["temporal"] == statistic
        ]
        feature = statistic_feature["feature"].iloc[0]
        array_out = out_dataset_dir / f"{feature}.npy"
        meta_out = out_dataset_dir / f"{feature}_meta.json"
        if not array_out.exists() or not meta_out.exists():
            all_existing = False
            break
    if all_existing:
        print(f"all existing: {name}")
        continue

    file_name = meteo_file_names[name]
    meteo_file = meteo_dir / f"{file_name}.nc"
    with xr.open_dataset(meteo_file) as meteo_ds:
        lats = meteo_ds["lat"].values
        lons = meteo_ds["lon"].values

    # cell mapping from lat/lon to x/y
    ys = calculate_coordinate_mapping(cells.lat.values, lats)
    xs = calculate_coordinate_mapping(cells.lon.values, lons)

    with xr.open_dataset(meteo_file) as meteo_ds:
        variable_name = [
            v for v in meteo_ds.data_vars if v not in ["time_bnds"]
        ][0]
        meteo = meteo_ds[variable_name]

    meteo_cells = meteo.values[:, ys, xs]

    missing = np.isnan(meteo_cells[0, ...])
    assert np.sum(missing) == 0, f"found {np.sum(missing)} missing cells"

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
            meteo_statistic = np.mean(meteo_cells, axis=0)
        elif statistic == "std":
            meteo_statistic = np.std(meteo_cells, axis=0)
        else:
            raise ValueError(f"unknown statistic: {statistic}")

        meteo_meta = {"samples": cells.index.values.tolist()}

        array_out.parent.mkdir(parents=True, exist_ok=True)
        np.save(array_out, meteo_statistic)
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_out, "w") as f:
            json.dump(meteo_meta, f, default=str, indent=4)

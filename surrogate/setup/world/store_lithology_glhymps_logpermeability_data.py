import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

prepare_dir = pl.Path("../../prepare/saves")
litho_dir = pl.Path("../../../transfer_data/lithology/glhymps")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
resolution = 5 / 60
name = "logpermeability"
litho_file_names = {
    "porosity": "glhymps_porosity_30sec_global",
    "permeability": "glhymps_permeability_30sec_global",
    "logpermeability": "glhymps_log-permeability_30sec_global",
}

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "lithology"]
sector_features = sector_features.loc[
    sector_features["name"].isin(litho_file_names.keys())
]
name_features = sector_features.loc[sector_features["name"] == name]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

file_name = litho_file_names[name]
litho_file = litho_dir / f"{file_name}.nc"
with xr.open_dataarray(litho_file) as litho:
    pass

litho_statistics = {s: [] for s in name_features["spatial"]}

i, (index, row) = next(enumerate(cells.iterrows()))
i = 10000
index = cells.index[i]
row = cells.iloc[i]
for i, (index, row) in enumerate(cells.iterrows()):
    if i % 100000 == 0:
        print(f"cell {i} out of {len(cells)}")

    lon = row["lon"]
    lat = row["lat"]
    litho_cell = litho.sel(
        lon=slice(lon - resolution / 2, lon + resolution / 2),
        lat=slice(lat + resolution / 2, lat - resolution / 2),
    )
    litho_cell = litho_cell.values

    statistic = name_features["spatial"].iloc[0]
    for statistic in name_features["spatial"]:
        if statistic == "avg":
            litho_cell_statistic = np.nanmean(litho_cell).item()
        elif statistic == "std":
            litho_cell_statistic = np.nanstd(litho_cell).item()
        else:
            raise ValueError(f"unknown statistic: {statistic}")

        litho_statistics[statistic].append(litho_cell_statistic)

litho_statistics = {
    s: np.array(litho_statistics[s], dtype=np.float32)
    for s in litho_statistics.keys()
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

    litho_statistic = litho_statistics[statistic]
    litho_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, litho_statistic)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(litho_meta, f, default=str, indent=4)

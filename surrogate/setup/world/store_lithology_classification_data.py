import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

from setup.world.utils.coordinate_mapping import calculate_coordinate_mapping

prepare_dir = pl.Path("../../prepare/saves")
classification_dir = pl.Path("../../../transfer_data/lithology/glim")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
resolution = 5 / 60

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "lithology"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

classification_file = classification_dir / f"glim_wgs84_0point5deg.txt.nc"
with xr.open_dataarray(classification_file) as lithology:
    lats = lithology["lat"].values
    lons = lithology["lon"].values

# cell mapping from lat/lon to x/y
ys = calculate_coordinate_mapping(cells.lat.values, lats)
xs = calculate_coordinate_mapping(cells.lon.values, lons)

lithology_cells = lithology.values[ys, xs]
lithology_cells[np.isnan(lithology_cells)] = -1
lithology_cells = lithology_cells.astype(np.int32)

# 1: Unconsolidated Sediments
# 2: Basic Volcanic Rocks
# 3: Siliciclastic Sedimentary Rocks
# 4: Basic Plutonic Rocks
# 5: Mixed Sedimentary Rocks
# 6: Carbonate Sedimentary Rocks
# 7: Acidic Volcanic Rocks
# 8: Metamorphic Rocks
# 9: Acid Plutonic Rocks
# 10: Intermediate Volcanic Rocks
# 11: Water Bodies
# 12: Pyroclastic
# 13: Intermediate Plutonic Rocks
# 14: Evaporites
# 15: No Data
# 16: Ice and Glacier

unconsolidated = lithology_cells == 1
siliciclastic = lithology_cells == 3
mixed = lithology_cells == 5
carbonate = lithology_cells == 6
metamorphic = lithology_cells == 8
volcanic = np.isin(lithology_cells, [2, 7, 10])
plutonic = np.isin(lithology_cells, [4, 9, 13])
other = np.isin(lithology_cells, [12, 14])
ignore = np.isin(lithology_cells, [11, 15, 16])
lithologies_cells = {
    "unconsolidated": unconsolidated,
    "siliciclastic": siliciclastic,
    "mixed": mixed,
    "carbonate": carbonate,
    "metamorphic": metamorphic,
    "volcanic": volcanic,
    "plutonic": plutonic,
    "other": other,
}

mask = lithology_cells > 0
total = (
    unconsolidated
    + siliciclastic
    + mixed
    + carbonate
    + metamorphic
    + volcanic
    + plutonic
    + other
    + ignore
)
assert np.allclose(total[mask], 1)

name = sector_features["name"].iloc[0]
for name in sector_features["name"]:
    if name not in lithologies_cells:
        continue
    print(f"name: {name}")

    name_features = sector_features.loc[sector_features["name"] == name]

    feature = name_features["feature"].iloc[0]
    array_out = out_dataset_dir / f"{feature}.npy"
    meta_out = out_dataset_dir / f"{feature}_meta.json"
    # if array_out.exists() and meta_out.exists():
    #     print(f'array_out and meta_out exists: {array_out} and {meta_out}')
    #     continue

    lithology_cells = lithologies_cells[name].astype(np.float32)

    lithology_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, lithology_cells)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(lithology_meta, f, default=str, indent=4)

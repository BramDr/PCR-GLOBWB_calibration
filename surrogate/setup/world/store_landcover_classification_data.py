import pathlib as pl
import pandas as pd
import numpy as np
import rioxarray as rxr
import xarray as xr
import json

prepare_dir = pl.Path("../../prepare/saves")
classification_dir = pl.Path("../../../transfer_data/landcover/modis")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
resolution = 5 / 60

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "landcover"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

classification_file = (
    classification_dir / f"MCD12C1.A2020001.061.2022172062638.hdf"
)

with rxr.open_rasterio(
    classification_file, group="MOD12C1", variable="Land_Cover_Type_1_Percent"
) as landcover_ds:
    landcover = landcover_ds["Land_Cover_Type_1_Percent"].values

# 0: Water
# 1: Evergreen Needleleaf forest
# 2: Evergreen Broadleaf forest
# 3: Deciduous Needleleaf forest
# 4: Deciduous Broadleaf forest
# 5: Mixed forest
# 6: Closed shrublands
# 7: Open shrublands
# 8: Woody savannas
# 9: Savannas
# 10: Grasslands
# 11: Permanent wetlands
# 12: Croplands
# 13: Urban and built-up
# 14: Cropland/Natural vegetation mosaic
# 15: Snow and ice
# 16: Barren
# 255: Fill Value

forest = np.sum(landcover[1:6, ...], axis=0)
grassland = np.sum(landcover[6:12, ...], axis=0)
cropland = np.sum(landcover[[12, 14], ...], axis=0)
barren = landcover[16, ...]
water = landcover[0, ...]
impermeable = np.sum(landcover[[13, 15], ...], axis=0)
landcovers = {
    "forest": forest,
    "grassland": grassland,
    "cropland": cropland,
    "barren": barren,
    "water": water,
    "impermeable": impermeable,
}

total = forest + grassland + cropland + barren + water + impermeable
assert np.allclose(total, 100)

name = sector_features["name"].iloc[0]
for name in sector_features["name"]:
    if name == "lai":
        continue
    print(f"name: {name}")

    name_features = sector_features.loc[sector_features["name"] == name]

    feature = name_features["feature"].iloc[0]
    array_out = out_dataset_dir / f"{feature}.npy"
    meta_out = out_dataset_dir / f"{feature}_meta.json"
    # if array_out.exists() and meta_out.exists():
    #     print(f'array_out and meta_out exists: {array_out} and {meta_out}')
    #     continue

    landcover = landcovers[name]
    landcover = xr.DataArray(
        landcover,
        coords={"y": landcover_ds.y, "x": landcover_ds.x},
        dims=["y", "x"],
    )

    landcover_cells = []

    for i, (index, row) in enumerate(cells.iterrows()):
        if i % 100000 == 0:
            print(f"cell {i} out of {len(cells)}")

        lon = row["lon"]
        lat = row["lat"]
        landcover_cell = landcover.sel(
            x=slice(lon - resolution / 2, lon + resolution / 2),
            y=slice(lat + resolution / 2, lat - resolution / 2),
        )
        landcover_cell = landcover_cell.values

        landcover_cell_statistic = np.nanmean(landcover_cell).item()
        landcover_cells.append(landcover_cell_statistic)
    landcover_cells = np.array(landcover_cells)

    landcover_cells = landcover_cells / 100  # Convert to fraction

    landcover_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, landcover_cells)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(landcover_meta, f, default=str, indent=4)

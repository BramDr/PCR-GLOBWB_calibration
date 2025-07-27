import pathlib as pl
import pandas as pd
import numpy as np
import xarray as xr
import json

prepare_dir = pl.Path("../../prepare/saves")
soil_dir = pl.Path("../../../transfer_data/soil/wsb")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves")
dataset = "input"
resolution = 5 / 60

classifications = {
    "undeveloped": ["CM", "CR", "FL_LP_RG_Rocks", "VR", "AR_Dunes"],
    "oxidechem": ["AN", "GL_PL_Stagnosol", "FR_NT_PT", "PZ_HR"],
    "clayacc": ["LV_AL_PD", "LX_AC"],
    "saltacc": ["DU_CA_GY_SC"],
    "humaninf": ["AT"],
    "organicrich": ["KS_CH_PH"],
    "ignore": ["Glacier_Snow", "InlandWater", "NoData", "UR"],
}

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

sector_features = features.loc[features["sector"] == "soil"]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

out_dataset_dir = out_dir / dataset

soils = {}

for soil_name, subsoil_names in classifications.items():

    subsoil = None
    subsoil_name = subsoil_names[0]
    for subsoil_name in subsoil_names:
        print(f"subsoil_name: {subsoil_name}")
        subsoil_file = soil_dir / f"{subsoil_name}.nc"
        with xr.open_dataarray(subsoil_file) as subsoil_da:
            pass
        if subsoil is None:
            subsoil = subsoil_da.values
        else:
            subsoil = np.maximum(subsoil, subsoil_da.values)
    soils[soil_name] = subsoil

undeveloped = soils["undeveloped"]
oxides = soils["oxidechem"]
clay = soils["clayacc"]
salt = soils["saltacc"]
human = soils["humaninf"]
organic = soils["organicrich"]
ignore = soils["ignore"]

total = undeveloped + oxides + clay + salt + human + organic + ignore
undeveloped = undeveloped / total
oxides = oxides / total
clay = clay / total
salt = salt / total
human = human / total
organic = organic / total
ignore = ignore / total

soils["undeveloped"] = undeveloped
soils["oxide-chemistry"] = oxides
soils["clay-accumulate"] = clay
soils["salt-accumulate"] = salt
soils["human-influence"] = human
soils["organic-rich"] = organic
soils["ignore"] = ignore

name = sector_features["name"].iloc[0]
for name in sector_features["name"]:
    if name not in classifications.keys():
        continue
    print(f"name: {name}")

    name_features = sector_features.loc[sector_features["name"] == name]

    feature = name_features["feature"].iloc[0]
    array_out = out_dataset_dir / f"{feature}.npy"
    meta_out = out_dataset_dir / f"{feature}_meta.json"
    if array_out.exists() and meta_out.exists():
        print(f"array_out and meta_out exists: {array_out} and {meta_out}")
        continue

    soil = soils[name]
    soil = xr.DataArray(
        soil,
        coords={
            "lat": subsoil_da.lat,
            "lon": subsoil_da.lon,
        },
        dims=["lat", "lon"],
    )

    soil_cells = []

    for i, (index, row) in enumerate(cells.iterrows()):
        if i % 100000 == 0:
            print(f"cell {i} out of {len(cells)}")

        lon = row["lon"]
        lat = row["lat"]
        soil_cell = soil.sel(
            lon=slice(lon - resolution / 2, lon + resolution / 2),
            lat=slice(lat + resolution / 2, lat - resolution / 2),
        )
        soil_cell = soil_cell.values

        soil_cell_statistic = np.nanmean(soil_cell).item()
        soil_cells.append(soil_cell_statistic)
    soil_cells = np.array(soil_cells)

    soil_meta = {"samples": cells.index.values.tolist()}

    array_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(array_out, soil_cells)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(soil_meta, f, default=str, indent=4)

import pathlib as pl
import numpy as np
import pandas as pd
import scipy.spatial as sp
import json


prepare_dir = pl.Path("../../prepare/saves")
save_dir = pl.Path("saves")
bkp_dir = pl.Path("nan_backup")
dataset = "input"

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

save_dataset_dir = save_dir / dataset

files = save_dataset_dir.glob("*.npy")
files = sorted(files)

file = files[0]
file = files[-7]
for file in files:

    array = np.load(file)
    if not np.isnan(array).any():
        continue

    print(f"file: {file}")

    bkp_file = bkp_dir / file.relative_to(save_dir)
    bkp_file.parent.mkdir(parents=True, exist_ok=True)
    if not bkp_file.exists():
        np.save(bkp_file, array)
    else:
        print(f"bkp file exists: {bkp_file}")
        array = np.load(bkp_file)

    nan_indices = np.isnan(array)
    nan_indices = np.nonzero(nan_indices)[0]
    print(f"array nan {nan_indices.size} out of {array.size}")

    meta_file = file.parent / f"{file.stem}_meta.json"
    with open(meta_file, "r") as f:
        meta = json.load(f)

    samples = np.array(meta["samples"])
    lats = cells.loc[samples, "lat"].values
    lons = cells.loc[samples, "lon"].values
    lats[nan_indices] = 99999  # nan values should not be selected
    lons[nan_indices] = 99999  # nan values should not be selected
    coordinates = np.stack((lats, lons), axis=1)

    nan_samples = samples[nan_indices]
    nan_lats = cells.loc[nan_samples, "lat"].values
    nan_lons = cells.loc[nan_samples, "lon"].values
    nan_coordinates = np.stack((nan_lats, nan_lons), axis=1)

    tree = sp.KDTree(coordinates)
    distances, nearest_indices = tree.query(nan_coordinates)

    array[nan_indices] = array[nearest_indices]

    assert not np.isnan(array).any(), "NaN values still present"
    np.save(file, array)

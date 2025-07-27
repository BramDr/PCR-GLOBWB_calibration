import pathlib as pl
import numpy as np
import pandas as pd
import scipy.spatial as sp
import json


prepare_dir = pl.Path("../../prepare/saves")
save_dir = pl.Path("saves")
bkp_dir = pl.Path("inf_backup")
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
    if not np.isinf(array).any():
        continue

    print(f"file: {file}")

    bkp_file = bkp_dir / file.relative_to(save_dir)
    bkp_file.parent.mkdir(parents=True, exist_ok=True)
    if not bkp_file.exists():
        np.save(bkp_file, array)
    else:
        print(f"bkp file exists: {bkp_file}")
        array = np.load(bkp_file)

    inf_indices = np.isinf(array)
    inf_indices = np.nonzero(inf_indices)[0]
    print(f"array inf {inf_indices.size} out of {array.size}")

    meta_file = file.parent / f"{file.stem}_meta.json"
    with open(meta_file, "r") as f:
        meta = json.load(f)

    samples = np.array(meta["samples"])
    lats = cells.loc[samples, "lat"].values
    lons = cells.loc[samples, "lon"].values
    lats[inf_indices] = 99999  # inf values should not be selected
    lons[inf_indices] = 99999  # inf values should not be selected
    coordinates = np.stack((lats, lons), axis=1)

    inf_samples = samples[inf_indices]
    inf_lats = cells.loc[inf_samples, "lat"].values
    inf_lons = cells.loc[inf_samples, "lon"].values
    inf_coordinates = np.stack((inf_lats, inf_lons), axis=1)

    tree = sp.KDTree(coordinates)
    distances, nearest_indices = tree.query(inf_coordinates)

    array[inf_indices] = array[nearest_indices]

    assert not np.isinf(array).any(), "Inf values still present"
    np.save(file, array)

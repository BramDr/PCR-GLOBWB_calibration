import pathlib as pl
import numpy as np
import pandas as pd
import pickle as pkl
import pcraster as pcr
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

limits_file = pl.Path("../../../limits.csv")
prepare_dir = pl.Path("../../../../../../surrogate/prepare/saves")
world_dir = pl.Path("../../../../../../surrogate/setup/world/saves")
transfer_dir = pl.Path("../../../../../../surrogate/setup/transfer/functions")
out_dir = pl.Path("functions")
dataset = "input"

resolution = 1 / 12  # 5 arc-minutes
params = ["degreeDayFactor", "snowWaterHoldingCap", "refreezingCoeff"]

limits = pd.read_csv(limits_file, index_col=0)

lons = np.arange(-180 + resolution / 2, 180, resolution)
lats = np.arange(90 - resolution / 2, -90, -resolution)

nrRows = len(lats)
nrCols = len(lons)
cellSize = resolution
west = lons[0] - cellSize / 2
north = lats[0] + cellSize / 2
pcr.setclone(nrRows, nrCols, cellSize, west, north)

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

functions = [d.stem for d in transfer_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    param = params[0]
    for param in params:
        print(f"param: {param}")

        param_min = limits.loc[param, "min"]
        param_max = limits.loc[param, "max"]

        out_function_dir = out_dir / function
        pcrmap_out = out_function_dir / f"{param}_synthetic.map"
        if pcrmap_out.exists():
            print("already exists")
            continue

        # Load the transfer function
        transfer_function_dir = transfer_dir / function
        instance_file = transfer_function_dir / f"{param}_func.pkl"
        with open(instance_file, "rb") as f:
            instance = pkl.load(f)
        print(instance)

        array_norms = []
        meta = None

        features = instance.features
        for feature in features:
            world_dataset_dir = world_dir / dataset
            data = AMData().load(
                directories=[world_dataset_dir], features=[feature], verbose=0
            )
            array = data.array
            meta = data.meta

            array_min = np.min(array)
            array_max = np.max(array)
            array_range = array_max - array_min

            if array_range > 0:
                array_norm = (array - array_min) / array_range
            else:
                array_norm = np.zeros_like(array)
            assert not np.isnan(array_norm).any()
            array_norms.append(array_norm)
        meta["features"] = [param]

        param_array_norm = instance(array_norms)
        param_array = param_min + (param_max - param_min) * param_array_norm
        assert not np.isnan(param_array).any()

        array = np.full((nrRows, nrCols), np.nan, dtype=np.float32)
        xs = cells.loc[meta["samples"], "global_x"].values
        ys = cells.loc[meta["samples"], "global_y"].values
        array[ys, xs] = param_array[..., 0]
        plt.imshow(array)
        plt.colorbar()
        plt.show()

        pcrmap = pcr.numpy2pcr(pcr.Scalar, array, np.nan)
        pcrmap_out.parent.mkdir(parents=True, exist_ok=True)
        pcr.report(pcrmap, str(pcrmap_out))

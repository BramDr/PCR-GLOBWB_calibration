import pathlib as pl
import numpy as np
import pandas as pd
import pcraster as pcr
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

prepare_dir = pl.Path("../../../../../surrogate/prepare/saves")
setup_dir = pl.Path(
    "../../../../../surrogate/setup/transfer/saves_world/functions"
)
out_dir = pl.Path("functions")
dataset = "input"

resolution = 1 / 12  # 5 arc-minutes
variables = ["KSat1", "KSat2", "poreSizeBeta1", "poreSizeBeta2"]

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

functions = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    setup_function_dir = setup_dir / function

    variable = variables[0]
    for variable in variables:
        print(f"variable: {variable}")

        data = AMData().load(
            directories=[setup_function_dir], features=[variable]
        )
        array = data.array
        meta = data.meta
        assert not np.isnan(array).any()

        map_array = np.full((nrRows, nrCols), np.nan, dtype=np.float32)
        xs = cells.loc[meta["samples"], "global_x"].values
        ys = cells.loc[meta["samples"], "global_y"].values
        map_array[ys, xs] = array[..., 0]

        # plt.imshow(map_array)
        # plt.colorbar()
        # plt.show()

        pcrmap = pcr.numpy2pcr(pcr.Scalar, map_array, np.nan)

        out_function_dir = out_dir / function
        pcrmap_out = out_function_dir / f"{variable}_synthetic.map"
        pcrmap_out.parent.mkdir(parents=True, exist_ok=True)
        pcr.report(pcrmap, str(pcrmap_out))

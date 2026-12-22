import pathlib as pl
import pcraster as pcr
import pandas as pd
import zlib

import numpy as np
import matplotlib.pyplot as plt

limits_file = pl.Path(
    "../../../../../surrogate/prepare/input/parameters/limits.csv"
)
out_dir = pl.Path(".")
resolution = 1 / 12  # 5 arc-minutes

variables = [
    "KSat1",
    "KSat2",
    "poreSizeBeta1",
    "poreSizeBeta2",
]

limits = pd.read_csv(limits_file, index_col=0)

lons = np.arange(-180 + resolution / 2, 180, resolution)
lats = np.arange(90 - resolution / 2, -90, -resolution)

nrRows = len(lats)
nrCols = len(lons)
cellSize = resolution
west = lons[0] - cellSize / 2
north = lats[0] + cellSize / 2
pcr.setclone(nrRows, nrCols, cellSize, west, north)

seed = 19920223

variable = variables[0]
for variable in variables:
    print(f"variable: {variable}")

    rng = np.random.default_rng([seed, zlib.crc32(variable.encode())])

    value_min = limits.loc[variable, "min"]
    value_max = limits.loc[variable, "max"]
    value_distribution = limits.loc[variable, "distribution"]

    if value_distribution == "log":
        rand_array = rng.lognormal(size=(len(lats), len(lons)))
        replace = rand_array > 10
        rand_array[replace] = rng.random(replace.sum()) * 10
        rand_array = rand_array / 10  # Scale to [0, 1]
    elif value_distribution == "normal":
        rand_array = rng.normal(0, 1, size=(len(lats), len(lons)))
        replace = rand_array < -2
        rand_array[replace] = rng.random(replace.sum()) * 2
        replace = rand_array > 2
        rand_array[replace] = rng.random(replace.sum()) * 2
        rand_array = (rand_array + 2) / 4  # Scale to [0, 1]
    elif value_distribution == "uniform":
        rand_array = rng.random((len(lats), len(lons)))
    else:
        raise ValueError(f"Unknown distribution: {value_distribution}")

    value_array = value_min + rand_array * (value_max - value_min)

    # plt.hist(value_array.flatten(), bins=32)
    # plt.title(variable)
    # plt.show()

    pcrmap = pcr.numpy2pcr(pcr.Scalar, value_array, np.nan)
    # pcr.aguila(pcrmap)

    pcrmap_out = out_dir / f"{variable}_artificial.map"
    pcrmap_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(pcrmap, str(pcrmap_out))

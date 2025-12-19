import pathlib as pl

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

parameter_file = pl.Path("soilProperties5ArcMin.nc")
parameter_vars = ["KSat1", "KSat2", "poreSizeBeta1", "poreSizeBeta2"]

with xr.open_dataset(parameter_file) as parameter:
    for var in parameter_vars:
        values = parameter[var].values

        stats = {}
        for q in [2, 5, 10, 25, 50, 75, 90, 95, 98]:
            stats[f"q{q:02d}"] = np.nanpercentile(values, q)

        print(
            "parameter",
            var,
            *[f"{k}: {v:.4f}" for k, v in stats.items()],
        )

        stats = {}
        stats["mean"] = np.nanmean(values)
        stats["std"] = np.nanstd(values)
        stats["mean-2.5std"] = stats["mean"] - 2.5 * stats["std"]
        stats["mean+2.5std"] = stats["mean"] + 2.5 * stats["std"]

        print(
            "parameter",
            var,
            *[f"{k}: {v:.4f}" for k, v in stats.items()],
        )

        # plt.hist(values.flatten(), bins=32)
        # plt.title(f"{var}")
        # plt.show()

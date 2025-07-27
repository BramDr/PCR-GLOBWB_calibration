import pathlib as pl

import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

groundwater_file = pl.Path("groundwaterProperties5ArcMin.nc")
groundwater_vars = ["recessionCoeff"]
soil_file = pl.Path("soilProperties5ArcMin.nc")
soil_vars = ["KSat1", "KSat2", "poreSizeBeta1", "poreSizeBeta2"]

with xr.open_dataset(groundwater_file) as groundwater:
    for var in groundwater_vars:
        values = groundwater[var].values
        print(
            "groundwater",
            var,
            f"{np.nanpercentile(values, 2):.4f}",
            f"{np.nanpercentile(values, 98):.4f}",
        )
        plt.hist(values.flatten(), bins=32)
        plt.title(f"groundwater {var}")
        plt.show()


with xr.open_dataset(soil_file) as soil:
    for var in soil_vars:
        values = soil[var].values
        print(
            "soil",
            var,
            f"{np.nanpercentile(values, 2):.4f}",
            f"{np.nanpercentile(values, 98):.4f}",
        )
        plt.hist(values.flatten(), bins=32)
        plt.title(f"groundwater {var}")
        plt.show()

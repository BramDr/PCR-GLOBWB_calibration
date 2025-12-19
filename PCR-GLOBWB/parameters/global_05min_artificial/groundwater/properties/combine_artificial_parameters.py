import pathlib as pl
import numpy as np
import xarray as xr
import pcraster as pcr

parameter_dir = pl.Path("../../../")
save_dir = pl.Path(".")
out_dir = pl.Path(".")

groundwater_file = (
    parameter_dir
    / "global_05min_release"
    / "groundwater"
    / "properties"
    / "groundwaterProperties5ArcMin.nc"
)

params = ["recessionCoeff"]

with xr.open_dataset(groundwater_file) as groundwater_ds:
    pass

param = params[0]
for param in params:
    print(f"param: {param}")

    param_file = save_dir / f"{param}_artificial.map"
    pcrmap = pcr.readmap(str(param_file))
    array = pcr.pcr2numpy(pcrmap, np.nan)

    soil = groundwater_ds[param]
    soil.values = array

groundwater_out = out_dir / groundwater_file.name
groundwater_tmp = groundwater_out.with_suffix(f".tmp{groundwater_out.suffix}")
groundwater_tmp.parent.mkdir(parents=True, exist_ok=True)
groundwater_ds.to_netcdf(groundwater_tmp)
groundwater_tmp.rename(groundwater_out)

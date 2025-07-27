import pathlib as pl
import numpy as np
import xarray as xr
import pcraster as pcr

parameter_dir = pl.Path("../../../")
save_dir = pl.Path("functions")
out_dir = pl.Path("functions")
dataset = "input"

soil_file = (
    parameter_dir
    / "global_05min_release"
    / "landSurface"
    / "soil"
    / "soilProperties5ArcMin.nc"
)

params = ["KSat1", "KSat2", "poreSizeBeta1", "poreSizeBeta2"]

functions = [d.stem for d in save_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    soil_out = out_dir / function / soil_file.name
    if soil_out.exists():
        print("already exists")
        continue

    with xr.open_dataset(soil_file) as soil_ds:
        pass

    param = params[0]
    for param in params:
        print(f"param: {param}")

        param_file = save_dir / function / f"{param}_synthetic.map"
        pcrmap = pcr.readmap(str(param_file))
        array = pcr.pcr2numpy(pcrmap, np.nan)

        soil = soil_ds[param]
        soil.values = array

    soil_tmp = soil_out.with_suffix(f".tmp{soil_out.suffix}")
    soil_tmp.parent.mkdir(parents=True, exist_ok=True)
    soil_ds.to_netcdf(soil_tmp)
    soil_tmp.rename(soil_out)

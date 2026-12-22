import pathlib as pl

import numpy as np
import pandas as pd
import pcraster as pcr

parameter_dir = pl.Path(".")
max_abs_correlation = 0.01
n_cells = 1_000_000

parameter_files = {
    "arnoBeta": "landSurface/landCover/soil/arnoBeta_artificial.map",
    "degreeDayFactor": "landSurface/landCover/snow/degreeDayFactor_artificial.map",
    "KSat1": "landSurface/soil/KSat1_artificial.map",
    "KSat2": "landSurface/soil/KSat2_artificial.map",
    "poreSizeBeta1": "landSurface/soil/poreSizeBeta1_artificial.map",
    "poreSizeBeta2": "landSurface/soil/poreSizeBeta2_artificial.map",
    "baseflow_exponent": "groundwater/properties/baseflow_exponent_artificial.map",
    "recessionCoeff": "groundwater/properties/recessionCoeff_artificial.map",
    "manningsN": "routing/channel_properties/manningsN_artificial.map",
}

rng = np.random.default_rng(0)
cells = None
values = {}
for parameter, parameter_file in parameter_files.items():
    pcrmap = pcr.readmap(str(parameter_dir / parameter_file))
    array = pcr.pcr2numpy(pcrmap, np.nan).flatten()
    if cells is None:
        cells = rng.choice(array.size, size=n_cells, replace=False)
    values[parameter] = array[cells]
values = pd.DataFrame(values)

pd.set_option("display.width", 200)
print(values.describe().T)

correlation = values.corr(method="spearman")
print(correlation.round(4))

off_diagonal = correlation.where(~np.eye(len(correlation), dtype=bool))
worst = off_diagonal.abs().max().max()
print(f"max |spearman r| between parameters: {worst:.4f}")
if not worst < max_abs_correlation:
    raise SystemExit(
        f"Parameters are not independent (max |r| = {worst:.4f} >= {max_abs_correlation})"
    )
print("Parameters are independent")

import pathlib as pl

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

prepare_dir = pl.Path("../../../../prepare/saves")
predict_dir = pl.Path(
    "../../../../predict/subbasins_notrain/TSR/saves/routing/test/functions/lin_lin/output"
)
setup_dir = pl.Path(
    "../../../../setup/subbasins/routing/saves/test/functions/lin_lin/output"
)

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = prepare_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

data = AMData().load(
    directories=[predict_dir],
    features=["discharge_flux"],
    name="1713",
)

array = data.array[..., 0]
meta = data.meta
data_cells = cells.loc[meta["samples"]]
data_ldd = ldd.loc[meta["samples"]]

min_x = data_cells["local_x"].min()
max_x = data_cells["local_x"].max()
min_y = data_cells["local_y"].min()
max_y = data_cells["local_y"].max()
nrows = max_y - min_y + 1
ncols = max_x - min_x + 1

array_mean = array.mean(axis=0)
selection = array_mean > 300

plot_array = np.full((nrows, ncols), np.nan)
plot_array[data_cells["local_y"] - min_y, data_cells["local_x"] - min_x] = (
    selection
)
plt.imshow(plot_array)
plt.colorbar()
plt.show()

selection_cells = data_cells.loc[selection]
selection_ldd = data_ldd.loc[selection]
selection2 = selection & (data_ldd["waterbody_id"] == 1021).to_numpy()

plot_array = np.full((nrows, ncols), np.nan)
plot_array[data_cells["local_y"] - min_y, data_cells["local_x"] - min_x] = (
    selection2
)
plt.imshow(plot_array)
plt.colorbar()
plt.show()

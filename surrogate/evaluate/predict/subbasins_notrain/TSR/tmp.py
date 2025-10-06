import pathlib as pl

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

sample = 2757142

setup_dir = pl.Path("../../../../setup/subbasins/routing/saves/test/input")
data = AMData().load(
    directories=[setup_dir],
    features=[
        "routing_area_sum_agg",
    ],
    name="1713",
)

array = data.array
meta = data.meta
array = array[:, meta["samples"] == sample, :]
area = array[..., 0, 0]

setup_dir = pl.Path(
    "../../../../setup/subbasins/routing/saves/test/functions/lin_lin/output"
)
data = AMData().load(
    directories=[setup_dir],
    features=[
        "discharge_flux",
        "surface_storage_flux",
        "surface_storage_mean",
    ],
    name="1713",
)

array = data.array
meta = data.meta
array = array[:, meta["samples"] == sample, :]
discharge = array[..., 0, 0]
surface_storage_flux = array[..., 0, 1]
surface_storage_mean = array[..., 0, 2]

predict_dir = pl.Path(
    "../../../../predict/subbasins_notrain/TSW/saves_bkp/routing/test/functions/lin_lin/output"
)
data = AMData().load(
    directories=[predict_dir],
    features=[
        "discharge_flux",
        "surface_storage_flux",
        "surface_storage_mean",
    ],
    name="1713",
)

array = data.array
meta = data.meta
array = array[:, meta["samples"] == sample, :]

plt.plot(array[..., 0, 0], label="predict")
plt.plot(discharge, label="setup")
plt.title("Discharge Flux")
plt.legend()
plt.show()
plt.plot(array[..., 0, 1], label="predict")
plt.plot(surface_storage_flux, label="setup")
plt.title("Surface Storage Flux")
plt.legend()
plt.show()
plt.plot(array[..., 0, 2], label="predict")
plt.plot(surface_storage_mean, label="setup")
plt.title("Surface Storage Mean")
plt.legend()
plt.show()

array_diff = np.diff(array[..., 0, 1], axis=0)
plt.plot(array_diff, label="predict flux diff")
plt.plot(discharge, label="setup")
plt.title("Surface Storage Flux Difference")
plt.legend()
plt.show()

array_diff = array[..., 0, 2] * (area / 86400)
array_diff = np.diff(array_diff, axis=0)
plt.plot(array_diff, label="predict mean diff")
plt.plot(discharge, label="setup")
plt.title("Surface Storage Mean Difference")
plt.legend()
plt.show()

import pathlib as pl
import datetime as dt
import configparser as cp
import sys

import pandas as pd
import numpy as np

from setup.utils.store_subset_data import store_subset_data

function = "lin_lin"
if sys.argv[0] == pl.Path(__file__).name and len(sys.argv) > 1:
    function = sys.argv[1]
    print(f"function: {function}")

configuration_file = pl.Path(
    "../../../../PCR-GLOBWB/configuration/05min_synthetic.ini"
)
prepare_dir = pl.Path("../../../prepare")
input_dir = pl.Path("../../input/landsurface")
functions_subdir = pl.Path("functions")
out_dir = pl.Path("saves")
start = dt.date(2000, 1, 1)
end = dt.date(2010, 12, 31)
temporal_fractions = {"train": 1, "validate": 1, "test": 1}

calibration_inputs = [
    "forest_degree_day_factor",
    "forest_arno_beta",
    "landSurface_upper_saturated_conductivity",
    "landSurface_lower_saturated_conductivity",
    "landSurface_upper_poresize_beta",
    "landSurface_lower_poresize_beta",
    "groundwater_recession_coefficient",
    "groundwater_baseflow_exponent",
    "routing_mannings_n",
]
calibration_outputs = [
    "runoff",
    "evapotranspiration",
    "upper_storage",
    "total_water_thickness",
    "snow_water_equivalent",
    "upstream_discharge",
]

prepare_base_dir = prepare_dir / "saves"
prepare_save_dir = prepare_dir / "worldwide" / "saves"

dates = pd.date_range(start=start, end=end, freq="D").to_pydatetime()
dates = np.array([datum.date() for datum in dates])

cells_file = prepare_save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

configuration = cp.RawConfigParser()
configuration.read(configuration_file)

for section in configuration.sections():
    for key, value in configuration.items(section):
        if "{function}" not in value:
            continue
        value = value.replace("{function}", function)
        configuration.set(section, key, value)

for dataset in ["input", "output"]:
    features_file = input_dir / f"features_{dataset}.csv"
    features = pd.read_csv(features_file, na_filter=False)
    features = features.replace({np.nan: ""})

    features = features.loc[
        features["feature"].isin(calibration_inputs + calibration_outputs)
    ]

    subsets = cells["subset"].unique()
    subsets = sorted(subsets)

    subset_subsets = []
    subset_cellss = []
    subset_datess = []

    for subset in subsets:
        subset_cells = cells.loc[cells["subset"] == subset]

        temporal_fraction = temporal_fractions[subset]
        subset_dates = dates[: int(len(dates) * temporal_fraction)]

        subset_subsets.append(subset)
        subset_cellss.append(subset_cells)
        subset_datess.append(subset_dates)

    store_subset_data(
        prepare_base_dir=prepare_base_dir,
        out_dir=out_dir,
        out_postfix=functions_subdir / function,
        subset_subsets=subset_subsets,
        subset_cellss=subset_cellss,
        subset_datess=subset_datess,
        features=features,
        configuration=configuration,
        dataset=dataset,
        verbose=2,
    )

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
base_dir = pl.Path("../../input")
input_dir = pl.Path("../../input/routing")
function_dir = pl.Path("../transfer/functions")
functions_subdir = pl.Path("functions")
out_dir = pl.Path("saves")
start = dt.date(2000, 1, 1)
end = dt.date(2010, 12, 31)
temporal_fractions = {"train": 1, "validate": 1, "test": 1}

calibration_inputs = ["routing_mannings_n_agg"]
calibration_outputs = [
    "surface_abstraction_flux",
    "runoff_flux",
    "upstream_discharge_flux",
    "discharge_flux",
    "surface_storage_mean",
    "surface_evaporation_flux",
]

prepare_base_dir = prepare_dir / "saves"
prepare_save_dir = prepare_dir / "subbasins" / "saves"

dates = pd.date_range(start=start, end=end, freq="D").to_pydatetime()
dates = np.array([datum.date() for datum in dates])

stations_file = prepare_save_dir / "stations.parquet"
stations = pd.read_parquet(stations_file)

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

    subsets = stations["subset"].unique()
    subsets = sorted(subsets)

    subset_subsets = []
    subset_cellss = []
    subset_datess = []
    subset_names = []

    for subset in subsets:

        prepare_save_subset_dir = prepare_save_dir / subset
        cells_file = prepare_save_subset_dir / f"cells.parquet"
        cells = pd.read_parquet(cells_file)

        station_ids = cells["station"].unique()
        station_ids = sorted(station_ids)

        temporal_fraction = temporal_fractions[subset]
        station_dates = dates[: int(len(dates) * temporal_fraction)]

        for station_id in station_ids:
            station_cells = cells.loc[cells["station"] == station_id].copy()

            subset_subsets.append(subset)
            subset_cellss.append(station_cells)
            subset_datess.append(station_dates)
            subset_names.append(str(station_id))

    store_subset_data(
        prepare_base_dir=prepare_base_dir,
        out_dir=out_dir,
        out_postfix=functions_subdir / function,
        subset_subsets=subset_subsets,
        subset_cellss=subset_cellss,
        subset_datess=subset_datess,
        subset_names=subset_names,
        features=features,
        configuration=configuration,
        dataset=dataset,
        verbose=2,
    )

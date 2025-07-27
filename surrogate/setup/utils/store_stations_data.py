import pathlib as pl
import datetime as dt
import configparser as cp

import pandas as pd
import numpy as np

from setup.utils.store_subset_data import store_subset_data


def store_stations_data(
    base_dir: pl.Path,
    input_dir: pl.Path,
    prepare_save_dir: pl.Path,
    prepare_base_dir: pl.Path,
    out_dir: pl.Path,
    start: dt.date,
    end: dt.date,
    dataset: str,
    store_input: bool = True,
    store_output: bool = True,
    verbose: int = 1,
) -> None:

    features_file = input_dir / f"features_{dataset}.csv"
    features = pd.read_csv(features_file, na_filter=False)
    features = features.replace({np.nan: ""})

    configuration_file = base_dir / f"configuration.ini"
    configuration = cp.RawConfigParser()
    configuration.read(configuration_file)

    stations_file = prepare_save_dir / "stations.parquet"
    stations = pd.read_parquet(stations_file)

    subsets = stations["subset"].unique()
    subsets = sorted(subsets)

    subset_cells_dict = {}
    subset_dates_dict = {}

    for subset in subsets:
        prepare_save_subset_dir = prepare_save_dir / subset

        subset_cells_file = prepare_save_subset_dir / "cells.parquet"
        subset_cells = pd.read_parquet(subset_cells_file)

        for station in subset_cells["station"].unique():
            station_cells = subset_cells[subset_cells["station"] == station]
            subset_cells_dict[f"{subset}/{station}"] = station_cells

            station_start = stations.at[station, "d_start"]
            station_start = dt.date(station_start, 1, 1)
            station_end = stations.at[station, "d_end"]
            station_end = dt.date(station_end, 12, 31)
            station_start = max(start, station_start)
            station_end = min(end, station_end)
            station_dates = pd.date_range(
                start=station_start, end=station_end, freq="D"
            ).to_pydatetime()
            station_dates = np.array([datum.date() for datum in station_dates])
            subset_dates_dict[f"{subset}/{station}"] = station_dates

    store_subset_data(
        prepare_base_dir=prepare_base_dir,
        out_dir=out_dir,
        subset_cells_dict=subset_cells_dict,
        subset_dates_dict=subset_dates_dict,
        features=features,
        configuration=configuration,
        dataset=dataset,
        store_input=store_input,
        store_output=store_output,
        verbose=verbose - 1,
    )

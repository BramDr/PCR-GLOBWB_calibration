import pathlib as pl
import datetime as dt
import configparser as cp

import pandas as pd
import numpy as np

from setup.utils.store_subset_data import store_subset_data


def store_model_data(
    base_dir: pl.Path,
    input_dir: pl.Path,
    prepare_save_dir: pl.Path,
    prepare_base_dir: pl.Path,
    out_dir: pl.Path,
    start: dt.date,
    end: dt.date,
    dataset: str,
    temporal_fractions: dict[str, float],
    out_postfix: pl.Path = pl.Path("."),
    store_input: bool = True,
    store_output: bool = True,
    configuration_file: str = "configuration.ini",
    verbose: int = 1,
) -> None:

    dates = pd.date_range(start=start, end=end, freq="D").to_pydatetime()
    dates = np.array([datum.date() for datum in dates])

    features_file = input_dir / f"features_{dataset}.csv"
    features = pd.read_csv(features_file, na_filter=False)
    features = features.replace({np.nan: ""})

    configuration_file = base_dir / configuration_file
    configuration = cp.RawConfigParser()
    configuration.read(configuration_file)

    cells_file = prepare_save_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)

    subsets = cells["subset"].unique()
    subsets = sorted(subsets)

    subset_cells_dict = {}
    subset_dates_dict = {}

    for subset in subsets:
        subset_cells = cells.loc[cells["subset"] == subset]
        subset_cells_dict[subset] = subset_cells

        temporal_fraction = temporal_fractions[subset]
        subset_dates = dates[: int(len(dates) * temporal_fraction)]
        subset_dates_dict[subset] = subset_dates

    store_subset_data(
        prepare_base_dir=prepare_base_dir,
        out_dir=out_dir,
        subset_cells_dict=subset_cells_dict,
        subset_dates_dict=subset_dates_dict,
        features=features,
        configuration=configuration,
        dataset=dataset,
        out_postfix=out_postfix,
        store_input=store_input,
        store_output=store_output,
        verbose=verbose - 1,
    )

import pathlib as pl
import datetime as dt
import configparser as cp

import pandas as pd
import numpy as np

from setup.utils.store_subset_data import store_subset_data

configuration_file = pl.Path(
    "../../../PCR-GLOBWB/configuration/05min_artificial.ini"
)
prepare_dir = pl.Path("../../prepare")
base_dir = pl.Path("../input")
input_dir = pl.Path("../input/transfer")
out_dir = pl.Path("saves_artificial")
date = dt.date(2000, 1, 1)
dataset = "output"

prepare_base_dir = prepare_dir / "saves"
prepare_save_dir = prepare_dir / "transfer" / "saves"

cells_file = prepare_save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

configuration = cp.RawConfigParser()
configuration.read(configuration_file)

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})

subsets = cells["subset"].unique()
subsets = sorted(subsets)

subset_subsets = []
subset_cellss = []
subset_datess = []

for subset in subsets:
    subset_cells = cells.loc[cells["subset"] == subset]
    subset_subsets.append(subset)
    subset_cellss.append(subset_cells)
    subset_datess.append(np.array([date]))

store_subset_data(
    prepare_base_dir=prepare_base_dir,
    out_dir=out_dir,
    subset_subsets=subset_subsets,
    subset_cellss=subset_cellss,
    subset_datess=subset_datess,
    features=features,
    configuration=configuration,
    dataset=dataset,
    verbose=2,
)

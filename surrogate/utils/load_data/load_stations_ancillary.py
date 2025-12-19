import pathlib as pl

import pandas as pd
import numpy as np
import torch

from typing import Sequence


def load_stations_ancillary(
    prepare_dir: pl.Path,
    subsets: Sequence[str] = ["train", "validate"],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, list[torch.Tensor]]],
]:
    stations_file = prepare_dir / "stations.parquet"
    stations = pd.read_parquet(stations_file)

    stationss = {}
    nsampless = {}
    detailss = {}

    for subset in subsets:

        prepare_subset_dir = prepare_dir / subset
        cells_file = prepare_subset_dir / "cells.parquet"
        cells = pd.read_parquet(cells_file)
        ldd_file = prepare_subset_dir / "ldd.parquet"
        ldd = pd.read_parquet(ldd_file)

        subset_stations = stations[stations["subset"] == subset]
        subset_stations = subset_stations.sort_values(by="area")
        station_ids = subset_stations.index.to_numpy(dtype=str)

        details = {}
        details["samples"] = []
        details["downstream"] = []
        details["orders"] = []
        details["waterbody_ids"] = []
        details["waterbody_outs"] = []

        for station_id in station_ids:
            station_cells = cells[cells["station"] == int(station_id)]
            station_ldd = ldd.loc[station_cells.index]

            samples = station_cells.index.to_numpy()
            samples = torch.from_numpy(samples)

            downstream = station_ldd["downstream"].to_numpy()
            downstream = torch.from_numpy(downstream)

            orders = station_cells["order"].to_numpy()
            orders = torch.from_numpy(orders)

            waterbody_ids = station_ldd["waterbody_id"].to_numpy()
            waterbody_ids = torch.from_numpy(waterbody_ids)

            waterbody_outs = station_ldd["waterbody_out"].to_numpy()
            waterbody_outs = torch.from_numpy(waterbody_outs)

            details["samples"].append(samples)
            details["downstream"].append(downstream)
            details["orders"].append(orders)
            details["waterbody_ids"].append(waterbody_ids)
            details["waterbody_outs"].append(waterbody_outs)

        stationss[subset] = station_ids
        nsampless[subset] = np.array([len(s) for s in details["samples"]])
        detailss[subset] = details

    return stationss, nsampless, detailss

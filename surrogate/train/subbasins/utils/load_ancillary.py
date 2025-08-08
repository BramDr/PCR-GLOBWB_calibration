import pathlib as pl

import pandas as pd
import numpy as np
import torch

from typing import Sequence


def load_ancillary(
    prepare_dir: pl.Path,
    subsets: Sequence[str] = ["train", "validate"],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, dict[str, dict[str, torch.Tensor]]],
]:
    stations_files = prepare_dir / "stations.parquet"
    stations = pd.read_parquet(stations_files)

    stationss = {}
    detailsss = {}

    for subset in subsets:
        detailsss[subset] = {}
        detailsss[subset]["samples"] = {}
        detailsss[subset]["downstream"] = {}
        detailsss[subset]["orders"] = {}
        detailsss[subset]["waterbody_ids"] = {}
        detailsss[subset]["waterbody_outs"] = {}

        subset_stations = stations[stations["subset"] == subset]
        subset_stations = subset_stations.sort_values(by="area")
        station_ids = subset_stations.index.to_numpy(dtype=str).tolist()
        stationss[subset] = station_ids

        prepare_subset_dir = prepare_dir / subset
        cells_files = prepare_subset_dir / "cells.parquet"
        cells = pd.read_parquet(cells_files)
        ldd_files = prepare_subset_dir / "ldd.parquet"
        ldd = pd.read_parquet(ldd_files)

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

            # print(
            #     f"station_id: {station_id}\n"
            #     f"\tsamples: {samples.shape}\n"
            #     f"\tdownstream: {downstream.shape}\n"
            #     f"\torders: {orders.shape}\n"
            #     f"\twaterbody_ids: {waterbody_ids.shape}\n"
            #     f"\twaterbody_outs: {waterbody_outs.shape}"
            # )

            detailsss[subset]["samples"][station_id] = samples
            detailsss[subset]["downstream"][station_id] = downstream
            detailsss[subset]["orders"][station_id] = orders
            detailsss[subset]["waterbody_ids"][station_id] = waterbody_ids
            detailsss[subset]["waterbody_outs"][station_id] = waterbody_outs

    return stationss, detailsss

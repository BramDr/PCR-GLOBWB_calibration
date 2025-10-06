import pathlib as pl

import pandas as pd
import torch

from typing import Sequence


def load_ancillary(
    prepare_dir: pl.Path,
    subsets: Sequence[str] = ["train", "validate"],
) -> dict[str, dict[str, dict[str, torch.Tensor]]]:

    cells_file = prepare_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)
    ldd_file = prepare_dir / "ldd.parquet"
    ldd = pd.read_parquet(ldd_file)

    detailss = {}

    for subset in subsets:
        detailss[subset] = {}

        subset_cells = cells[cells["subset"] == subset]
        subset_ldd = ldd.loc[subset_cells.index]

        samples = subset_cells.index.to_numpy()
        samples = torch.from_numpy(samples)

        downstream = subset_ldd["downstream"].to_numpy()
        downstream = torch.from_numpy(downstream)

        waterbody_ids = subset_ldd["waterbody_id"].to_numpy()
        waterbody_ids = torch.from_numpy(waterbody_ids)

        waterbody_outs = subset_ldd["waterbody_out"].to_numpy()
        waterbody_outs = torch.from_numpy(waterbody_outs)

        # print(
        #     f"station_id: {station_id}\n"
        #     f"\tsamples: {samples.shape}\n"
        #     f"\tdownstream: {downstream.shape}\n"
        #     f"\torders: {orders.shape}\n"
        #     f"\twaterbody_ids: {waterbody_ids.shape}\n"
        #     f"\twaterbody_outs: {waterbody_outs.shape}"
        # )

        detailss[subset]["samples"] = samples
        detailss[subset]["downstream"] = downstream
        detailss[subset]["waterbody_ids"] = waterbody_ids
        detailss[subset]["waterbody_outs"] = waterbody_outs

    return detailss

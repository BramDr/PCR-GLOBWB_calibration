import pathlib as pl

import pandas as pd
import torch

from typing import Sequence


def load_ancillary(
    prepare_dir: pl.Path,
    subsets: Sequence[str] = ["train", "validate"],
) -> dict[str, dict[str, torch.Tensor]]:

    cells_file = prepare_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)
    ldd_file = prepare_dir / "ldd.parquet"
    ldd = pd.read_parquet(ldd_file)

    detailss = {}

    for subset in subsets:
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

        details = {}
        details["samples"] = samples
        details["downstream"] = downstream
        details["waterbody_ids"] = waterbody_ids
        details["waterbody_outs"] = waterbody_outs

        detailss[subset] = details

    return detailss

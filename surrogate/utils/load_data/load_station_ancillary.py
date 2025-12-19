import pathlib as pl

import pandas as pd
import numpy as np
import torch

from typing import Sequence

from utils.load_data.load_stations_ancillary import load_stations_ancillary


def load_station_ancillary(
    prepare_dir: pl.Path,
    subsets: Sequence[str] = ["train", "validate"],
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, dict[str, list[torch.Tensor]]],
]:

    stationss, nsampless, detailss = load_stations_ancillary(
        prepare_dir=prepare_dir,
        subsets=subsets,
    )

    detailss = {
        k: {kk: torch.concatenate(vv) for kk, vv in v.items()}
        for k, v in detailss.items()
    }

    return stationss, nsampless, detailss

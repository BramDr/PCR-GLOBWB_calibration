import pathlib as pl
from typing import Sequence

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer
from utils.load_data.load_stations_tensors import load_stations_tensors


def load_station_tensors(
    setup_dir: pl.Path,
    dataset: str,
    features: Sequence[str],
    stationss: dict[str, np.ndarray],
    transformers: dict[str, ITransformer] | None = None,
    subsets: Sequence[str] = ["train", "validate"],
    functions_subdir: pl.Path = pl.Path("functions"),
    function: str | None = None,
    dates_slice: slice | None = None,
    samples_slice: slice | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:

    tensorss, metass = load_stations_tensors(
        setup_dir=setup_dir,
        dataset=dataset,
        features=features,
        stationss=stationss,
        transformers=transformers,
        subsets=subsets,
        functions_subdir=functions_subdir,
        function=function,
        dates_slice=dates_slice,
        samples_slice=samples_slice,
    )

    tensors = {k: torch.concatenate(vs, dim=-2) for k, vs in tensorss.items()}
    metas = {k: v[0].copy() for k, v in metass.items()}
    for subset in metas.keys():
        metas[subset]["samples"] = np.concatenate(
            [m["samples"] for m in metass[subset]]
        )

    return tensors, metas

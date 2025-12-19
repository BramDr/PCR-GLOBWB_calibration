import pathlib as pl
from typing import Sequence

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer
from utils.load_data.load_tensors import load_tensors


def load_stations_tensors(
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
) -> tuple[dict[str, list[torch.Tensor]], dict[str, list[dict]]]:

    tensorss = {}
    metass = {}
    for subset in subsets:
        tensors = []
        metas = []

        stations = stationss[subset]

        for station in stations:
            tensor, meta = load_tensors(
                setup_dir=setup_dir,
                dataset=dataset,
                features=features,
                transformers=transformers,
                subsets=[subset],
                functions_subdir=functions_subdir,
                function=function,
                name=station,
                dates_slice=dates_slice,
                samples_slice=samples_slice,
            )
            tensor = tensor[subset]
            meta = meta[subset]

            tensors.append(tensor)
            metas.append(meta)

        tensorss[subset] = tensors
        metass[subset] = metas

    return tensorss, metass

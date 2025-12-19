import pathlib as pl

import numpy as np
import pandas as pd

from evaluate.utils.SaveDatasetFunction import SaveDatasetFunction


class SaveDatasetHistogram(SaveDatasetFunction):

    def __init__(
        self,
        out_dir: pl.Path,
        force_output: bool = False,
        dates_index: int | None = -1,
    ):
        super().__init__(force_output=force_output)

        self.out_dir = out_dir
        self.dates_index = dates_index

    def plot_file(self) -> pl.Path:
        assert self.dataset_dir is not None
        assert self.feature is not None
        out_dataset_dir = self.out_dir / self.dataset_dir
        plot_file = out_dataset_dir / f"{self.feature}_hi.csv"
        return plot_file

    def __call__(
        self,
        array: np.ndarray,
        meta: dict,
    ):

        samples = meta["samples"]

        if self.dates_index is not None:
            array = array[self.dates_index, ...]
        else:
            ndates = array.shape[0]
            samples = np.repeat(samples, ndates)

        plot_dict = {
            "value": array.flatten(),
            "sample": samples,
        }

        self._store_dictionary(plot_dict)

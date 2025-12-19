import pathlib as pl

import numpy as np
import pandas as pd

from evaluate.utils.SaveDatasetFunction import SaveDatasetFunction


class SaveDatasetTimeseries(SaveDatasetFunction):

    def __init__(
        self,
        out_dir: pl.Path,
        statistics: list[str] = ["mean", "std", "median", "q25", "q75"],
        force_output: bool = False,
    ):
        super().__init__(force_output=force_output)

        self.out_dir = out_dir
        self.statistics = statistics

    def plot_file(self) -> pl.Path:
        assert self.dataset_dir is not None
        assert self.feature is not None
        out_dataset_dir = self.out_dir / self.dataset_dir
        plot_file = out_dataset_dir / f"{self.feature}_ts.csv"
        return plot_file

    def __call__(
        self,
        array: np.ndarray,
        meta: dict,
    ):

        sarrays = self._process_statistic(
            array=array,
            statistics=self.statistics,
            axis=1,
        )

        plot_dict = {
            **sarrays,
            "date": meta["dates"],
        }

        self._store_dictionary(plot_dict)

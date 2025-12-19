import pathlib as pl
import abc
import csv

import numpy as np
import pandas as pd


class SaveDatasetFunction(abc.ABC):

    def __init__(
        self,
        force_output: bool = False,
    ):
        self.force_output = force_output

        self.dataset_dir = None
        self.feature = None
        self.name = None
        self.plot_dicts = None

    @abc.abstractmethod
    def plot_file(self) -> pl.Path:
        pass

    def exists(self) -> bool:
        plot_file = self.plot_file()
        return plot_file.exists() and not self.force_output

    def save(self, plot_df: pd.DataFrame):
        plot_file = self.plot_file()
        plot_tmp = plot_file.with_suffix(f".tmp{plot_file.suffix}")
        plot_tmp.parent.mkdir(parents=True, exist_ok=True)
        plot_df.to_csv(plot_tmp, index=False)
        plot_tmp.rename(plot_file)

    def start_dataset(self, dataset_dir: pl.Path):
        self.dataset_dir = dataset_dir
        self.on_start_dataset()

    def end_dataset(self):
        assert self.dataset_dir is not None
        self.on_end_dataset()
        self.dataset_dir = None

    def start_feature(self, feature: str):
        self.feature = feature
        self.on_start_feature()

    def end_feature(self):
        assert self.feature is not None
        self.on_end_feature()
        self.feature = None

    def start_name(self, name: str | None):
        self.name = name
        self.on_start_name()

    def end_name(self):
        self.name = None
        self.on_end_name()

    def process(self, array: np.ndarray, meta: dict):
        if self.exists():
            return
        self.__call__(array=array, meta=meta)

    @abc.abstractmethod
    def __call__(self, array: np.ndarray, meta: dict):
        pass

    def _process_statistic(
        self,
        array: np.ndarray,
        statistics: list[str],
        axis: int,
    ) -> dict[str, np.ndarray]:
        sarrays = {}
        for stat in statistics:
            if stat == "mean":
                sarrays[stat] = np.mean(array, axis=axis)
            elif stat == "std":
                sarrays[stat] = np.std(array, axis=axis)
            elif stat == "median":
                sarrays[stat] = np.median(array, axis=axis)
            elif stat == "q25":
                sarrays[stat] = np.quantile(array, 0.25, axis=axis)
            elif stat == "q75":
                sarrays[stat] = np.quantile(array, 0.75, axis=axis)
            else:
                raise ValueError(f"Unknown statistic: {stat}")
        return sarrays

    def _store_dictionary(self, plot_dict: dict):
        self.plot_dicts[self.name] = plot_dict

    def on_start_dataset(self):
        pass

    def on_end_dataset(self):
        pass

    def on_start_feature(self):
        if self.exists():
            return
        self.plot_dicts = {}

    def on_end_feature(self):
        if self.exists():
            return

        plot_dfs = []
        for name, plot_dict in self.plot_dicts.items():
            plot_df = pd.DataFrame(plot_dict)
            if name is not None:
                plot_df["name"] = name
            plot_dfs.append(plot_df)

        plot_df = pd.concat(plot_dfs, ignore_index=True)
        assert not plot_df.isna().values.any(), "plot_df has NaN values"

        self.save(plot_df)
        self.plot_dicts = None

    def on_start_name(self):
        pass

    def on_end_name(self):
        pass

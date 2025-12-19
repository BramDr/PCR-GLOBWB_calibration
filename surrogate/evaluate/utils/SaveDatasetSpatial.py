import pathlib as pl

import numpy as np
import pandas as pd

from evaluate.utils.SaveDatasetFunction import SaveDatasetFunction


class SaveDatasetSpatial(SaveDatasetFunction):

    def __init__(
        self,
        prepare_dir: pl.Path,
        out_dir: pl.Path,
        add_prepare_subset: bool = False,
        select_cells_station: bool = False,
        spinup: int | None = None,
        map_waterbodies: bool = False,
        statistics: list[str] = ["mean", "median"],
        force_output: bool = False,
    ):
        super().__init__(force_output=force_output)

        self.prepare_dir = prepare_dir
        self.out_dir = out_dir
        self.add_prepare_subset = add_prepare_subset
        self.select_cells_station = select_cells_station
        self.spinup = spinup
        self.map_waterbodies = map_waterbodies
        self.statistics = statistics

        self.cells = None
        self.ldd = None

    def plot_file(self) -> pl.Path:
        assert self.dataset_dir is not None
        assert self.feature is not None
        out_dataset_dir = self.out_dir / self.dataset_dir
        plot_file = out_dataset_dir / f"{self.feature}_sp.csv"
        return plot_file

    def on_start_dataset(self):
        super().on_start_dataset()
        cells_file = self.prepare_dir / "cells.parquet"
        if self.add_prepare_subset:
            cells_file = (
                self.prepare_dir / self.dataset_dir.parts[0] / "cells.parquet"
            )
        self.cells = pd.read_parquet(cells_file)
        ldd_file = self.prepare_dir / "ldd.parquet"
        if self.add_prepare_subset:
            ldd_file = (
                self.prepare_dir / self.dataset_dir.parts[0] / "ldd.parquet"
            )
        self.ldd = pd.read_parquet(ldd_file)

    def on_end_dataset(self):
        super().on_end_dataset()
        self.cells = None
        self.ldd = None

    def __call__(
        self,
        array: np.ndarray,
        meta: dict,
    ):

        cells = self.cells.loc[meta["samples"]]
        if self.select_cells_station and self.name is not None:
            cells = cells.loc[cells["station"] == int(self.name)]

        if self.map_waterbodies:
            ldd = self.ldd.loc[meta["samples"]]

            # Map waterbody output over waterbody area
            out_ldd = ldd.loc[out_ldd["waterbody_out"]]

            for out_index, waterbody_id in out_ldd["waterbody_id"].items():
                if out_index not in meta["samples"]:
                    continue

                out_sel = meta["samples"] == out_index

                waterbody_ldd = ldd.loc[ldd["waterbody_id"] == waterbody_id]
                waterbody_sel = np.isin(meta["samples"], waterbody_ldd.index)

                array[:, waterbody_sel] = array[:, out_sel]

        if self.spinup is not None:
            array = array[self.spinup :, ...]

        sarrays = self._process_statistic(
            array=array,
            statistics=self.statistics,
            axis=0,
        )

        plot_dict = {
            **sarrays,
            "lat": cells["lat"].values,
            "lon": cells["lon"].values,
        }

        self._store_dictionary(plot_dict)

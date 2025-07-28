import pathlib as pl
import json
import pickle

import numpy as np

from .process_spatial import process_spatial
from .process_dates import process_dates
from utils.data.AMData import AMData


class SubsetMetadata:
    def __init__(
        self,
        samples: np.ndarray,
        lons: np.ndarray,
        lats: np.ndarray,
        dates: np.ndarray,
        out: pl.Path,
        name: str | None = None,
        json: bool = True,
    ) -> None:
        self.samples = samples
        self.lons = lons
        self.lats = lats
        self.dates = dates
        self.out = out
        self.name = name
        self.json = json

        self.reset()

    def reset(self) -> None:
        self.feature = None
        self.array_out = None
        self.meta_out = None
        self.exists = False
        self.value_lons = None
        self.value_lats = None
        self.s_indices = None
        self.s_mapping = None
        self.original_lons = None
        self.original_lats = None
        self.value_dates = None
        self.d_indices = None
        self.d_mapping = None
        self.original_dates = None
        self.arrays = None

        self.missing_mapping = {}

    def acquire_outputs(self, feature: str) -> None:

        self.feature = feature

        self.meta_out = self.out / f"{self.feature}_meta.pkl"
        if self.json:
            self.meta_out = self.meta_out.with_suffix(".json")

        self.array_out = self.out / f"{self.feature}.npy"
        if self.name is not None:
            self.array_out = self.array_out.with_suffix(".npz")

        self.exists = self.meta_out.exists() and self.array_out.exists()

        if self.exists and self.name is not None:
            if self.meta_out.suffix == ".pkl":
                with open(self.meta_out, "rb") as f:
                    meta = pickle.load(f)
            elif self.meta_out.suffix == ".json":
                with open(self.meta_out, "r") as f:
                    meta = json.load(f)
            if self.name not in meta:
                self.exists = False
            with np.load(self.array_out) as data:
                if self.name not in data:
                    self.exists = False

    def calculate_spatial_indices(
        self,
        value_lons: np.ndarray | None = None,
        value_lats: np.ndarray | None = None,
    ) -> None:

        self.value_lons = value_lons
        self.value_lats = value_lats

        # Get coordinate indices and mapping
        (
            _,
            self.s_indices,
            self.s_mapping,
            self.original_lons,
            self.original_lats,
        ) = process_spatial(
            lons=self.lons,
            lats=self.lats,
            array_lons=self.value_lons,
            array_lats=self.value_lats,
        )

    def calculate_temporal_indices(
        self,
        value_dates: np.ndarray | None = None,
    ) -> None:

        self.value_dates = value_dates

        # Get dates indices and mapping
        _, self.d_indices, self.d_mapping, _, self.original_dates = (
            process_dates(dates=self.dates, array_dates=self.value_dates)
        )

    def setup_arrays(self, d_len: int) -> None:

        self.arrays = []
        for _ in range(d_len):
            self.arrays.append(None)

    def expand_spatial_indices(
        self,
        nrows: int,
        ncols: int,
    ) -> None:
        if np.equal(self.s_mapping, np.arange(self.samples.size)).all():
            return

        lon_resolution = self.value_lons[1] - self.value_lons[0]
        lat_resolution = self.value_lats[1] - self.value_lats[0]
        lon_min_bound = self.value_lons[0] - lon_resolution / 2
        lon_max_bound = self.value_lons[-1] + lon_resolution / 2
        lat_min_bound = self.value_lats[0] - lat_resolution / 2
        lat_max_bound = self.value_lats[-1] + lat_resolution / 2
        lon_min_bound = round(lon_min_bound, 0)
        lon_max_bound = round(lon_max_bound, 0)
        lat_min_bound = round(lat_min_bound, 0)
        lat_max_bound = round(lat_max_bound, 0)

        new_lon_resolution = (lon_max_bound - lon_min_bound) / ncols
        new_lat_resolution = (lat_max_bound - lat_min_bound) / nrows
        new_value_lons = np.linspace(
            lon_min_bound + new_lon_resolution / 2,
            lon_max_bound - new_lon_resolution / 2,
            ncols,
        )
        new_value_lats = np.linspace(
            lat_min_bound + new_lat_resolution / 2,
            lat_max_bound - new_lat_resolution / 2,
            nrows,
        )

        self.calculate_spatial_indices(
            value_lons=new_value_lons, value_lats=new_value_lats
        )

        assert np.equal(self.s_mapping, np.arange(self.samples.size)).all()

    def _fill_array(
        self,
        array: np.ndarray,
        x: int,
        y: int,
    ) -> np.any:

        # If already filled before, use previous distance
        if (x, y) in self.missing_mapping:
            dist = self.missing_mapping[(x, y)]

            if dist is None:
                return np.nanmean(array)

            nearby_array = array[
                max(0, y - dist) : min(array.shape[0], y + dist + 1),
                max(0, x - dist) : min(array.shape[1], x + dist + 1),
            ]
            return np.nanmean(nearby_array)

        # Fix missing values with the average of nearby values
        for dist in [1, 2, 5, 10, 20, 50, 100]:
            nearby_array = array[
                max(0, y - dist) : min(array.shape[0], y + dist + 1),
                max(0, x - dist) : min(array.shape[1], x + dist + 1),
            ]
            if np.isnan(nearby_array).all():
                continue

            self.missing_mapping[(x, y)] = dist
            return np.nanmean(nearby_array)

        # If no nearby values, fix missing values with the average of all values
        self.missing_mapping[(x, y)] = None
        return np.nanmean(array)

    def set_array(self, array: np.ndarray, index: int) -> None:
        sample_array = array.flat[self.s_indices]

        # Fix missing values with the average of nearby values
        missing_indices = np.where(np.isnan(sample_array))[0]
        for missing_index in missing_indices:
            x = missing_index % array.shape[1]
            y = missing_index // array.shape[1]

            value = self._fill_array(array=array, x=x, y=y)

            sample_array[missing_index] = value

        self.arrays[index] = sample_array

    def _create_array(self, arrays: list[np.ndarray]) -> np.ndarray:

        arrays = [array for array in arrays if array is not None]

        array = np.array([])
        if len(arrays) > 0:
            array = np.stack(arrays, axis=0)
        array = array[..., None]

        return array

    def _create_meta(
        self,
        array: np.ndarray,
        feature: str,
        samples: np.ndarray,  # int
        s_mapping: np.ndarray,  # int
        original_lons: np.ndarray | None = None,  # float
        original_lats: np.ndarray | None = None,  # float
        dates: np.ndarray | None = None,  # dt.date
        original_dates: np.ndarray | None = None,  # dt.date
        d_mapping: np.ndarray | None = None,  # int
    ) -> dict:

        # remove unnecessary information
        if original_lons is not None:
            if original_lons.size == samples.size:
                original_lons = None
        if original_lats is not None:
            if original_lats.size == samples.size:
                original_lats = None
        if original_dates is not None:
            if original_dates.size == dates.size:
                original_dates = None
        if np.equal(s_mapping, np.arange(samples.size)).all():
            s_mapping = None
        if np.equal(s_mapping, np.zeros(samples.size)).all():
            s_mapping = None
        if np.equal(d_mapping, np.arange(dates.size)).all():
            d_mapping = None
        if np.equal(d_mapping, np.zeros(dates.size)).all():
            d_mapping = None

        meta = {
            "features": np.array([feature]),
            "samples": samples,
            "dates": dates,
            "spatial_mapping": s_mapping,
            "date_mapping": d_mapping,
            "original_lons": original_lons,
            "original_lats": original_lats,
            "original_dates": original_dates,
        }

        # Pop None values
        for key in list(meta.keys()):
            if meta[key] is None:
                meta.pop(key)

        # Sanity check
        assert array.shape[2] == len(meta["features"])
        if "spatial_mapping" in meta:
            assert array.shape[1] > max(meta["spatial_mapping"])
            assert len(meta["samples"]) == len(meta["spatial_mapping"])
        else:
            assert (
                array.shape[1] == len(meta["samples"]) or array.shape[1] == 1
            )
        if "date_mapping" in meta:
            assert array.shape[0] > max(meta["date_mapping"])
            assert len(meta["dates"]) == len(meta["date_mapping"])
        else:
            assert array.shape[0] == len(meta["dates"]) or array.shape[0] == 1
        if "original_lons" in meta:
            assert array.shape[1] == len(meta["original_lons"])
        if "original_lats" in meta:
            assert array.shape[1] == len(meta["original_lats"])
        if "original_dates" in meta:
            assert array.shape[0] == len(meta["original_dates"])

        return meta

    def store(self) -> None:
        array = self._create_array(self.arrays)
        meta = self._create_meta(
            array=array,
            feature=self.feature,
            samples=self.samples,
            s_mapping=self.s_mapping,
            original_lons=self.original_lons,
            original_lats=self.original_lats,
            dates=self.dates,
            original_dates=self.original_dates,
            d_mapping=self.d_mapping,
        )

        data = AMData(meta=meta, array=array)
        data.save(directory=self.out, json=self.json, name=self.name)

    def __repr__(self) -> str:
        string = f"SubsetMetadata [nsamples={len(self.samples)}, ndates={len(self.dates)}"
        if self.array_out is None or self.meta_out is None:
            string += f" , out={self.out}]"
        else:
            string += f" , array_out={self.array_out}, meta_out={self.meta_out} exists={self.exists}]"
        return string

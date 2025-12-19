import pathlib as pl
from typing import Sequence

import numpy as np
import pandas as pd

from utils.data.AMData import AMData
from evaluate.utils.SaveDatasetFunction import SaveDatasetFunction


def _get_lat_lon_indices(
    lats: np.ndarray,
    lons: np.ndarray,
    resolution: float,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:

    min_lat = round(lats.min() - resolution / 2, 3)
    max_lat = round(lats.max() + resolution / 2, 3)
    min_lon = round(lons.min() - resolution / 2, 3)
    max_lon = round(lons.max() + resolution / 2, 3)

    nglats = int(round((max_lat - min_lat) / resolution))
    nglons = int(round((max_lon - min_lon) / resolution))
    glats = np.linspace(
        max_lat - resolution / 2,
        min_lat + resolution / 2,
        nglats,
    )
    glons = np.linspace(
        min_lon + resolution / 2,
        max_lon - resolution / 2,
        nglons,
    )

    ulats, ulat_inverse = np.unique(lats, return_inverse=True)
    ulons, ulon_inverse = np.unique(lons, return_inverse=True)

    glat_indices = []
    for ulat in ulats:
        diff = np.abs(glats - ulat)
        glat_index = np.argmin(diff)
        glat_indices.append(glat_index)
    glat_indices = np.array(glat_indices)
    glat_indices = glat_indices[ulat_inverse]

    glon_indices = []
    for ulon in ulons:
        diff = np.abs(glons - ulon)
        glon_index = np.argmin(diff)
        glon_indices.append(glon_index)
    glon_indices = np.array(glon_indices)
    glon_indices = glon_indices[ulon_inverse]

    return glats, glons, glat_indices, glon_indices


def transform_spatial_to_map(
    data_dir: pl.Path,
    dataset: str,
    out_dir: pl.Path,
    resolution: float,
    statistic: str = "mean",
    patterns: Sequence[pl.Path] | None = None,
    force_output: bool = False,
):

    data_dataset_dirs = data_dir.rglob(f"{dataset}/")
    data_dataset_dirs = sorted(data_dataset_dirs)

    # save_dataset_dir = save_dataset_dirs[0]
    for data_dataset_dir in data_dataset_dirs:
        dataset_dir = data_dataset_dir.relative_to(data_dir)

        if patterns is not None:
            if not any(str(p) in str(dataset_dir) for p in patterns):
                continue

        print(f"dataset_dir: {dataset_dir}")

        spatial_files = data_dataset_dir.rglob("*_sp.csv")
        spatial_files = sorted(
            [f for f in spatial_files if not f.is_symlink()]
        )

        if len(spatial_files) == 0:
            continue

        spatial_file = spatial_files[0]
        for spatial_file in spatial_files:
            print(f"spatial_file: {spatial_file.stem}")

            map_out = (
                out_dir
                / dataset_dir
                / spatial_file.name.replace("_sp.csv", "_map.npz")
            )
            if map_out.exists() and not force_output:
                print("Exists, skipping")
                continue

            spatial = pd.read_csv(spatial_file)

            assert "lat" in spatial.columns
            assert "lon" in spatial.columns
            assert statistic in spatial.columns

            names = [None]
            if "name" in spatial.columns:
                names = spatial["name"].unique()

            store_arrays = {}

            for name in names:

                name_spatial = spatial
                if name is not None:
                    name_spatial = spatial[spatial["name"] == name]

                glats, glons, glat_indices, glon_indices = (
                    _get_lat_lon_indices(
                        lats=name_spatial["lat"],
                        lons=name_spatial["lon"],
                        resolution=resolution,
                    )
                )
                sgarray = np.full((glats.size, glons.size), np.nan)
                sgarray[glat_indices, glon_indices] = name_spatial[
                    statistic
                ].values

                arrays = {
                    "data": sgarray,
                    "lats": glats,
                    "lons": glons,
                }
                store_arrays[name] = arrays

            save_arrays = {}
            for name, arrays in store_arrays.items():
                if name is not None:
                    save_arrays[f"{name}_data"] = arrays["data"]
                    save_arrays[f"{name}_lats"] = arrays["lats"]
                    save_arrays[f"{name}_lons"] = arrays["lons"]
                else:
                    save_arrays["data"] = arrays["data"]
                    save_arrays["lats"] = arrays["lats"]
                    save_arrays["lons"] = arrays["lons"]

            names = list(store_arrays.keys())
            names = np.array(names)
            if names[0] is not None:
                save_arrays["names"] = names

            map_tmp = map_out.with_suffix(f".tmp{map_out.suffix}")
            map_tmp.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                map_tmp,
                **save_arrays,
            )
            map_tmp.rename(map_out)

            del store_arrays
            del save_arrays

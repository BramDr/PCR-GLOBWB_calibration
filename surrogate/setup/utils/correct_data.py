import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def _correct_fixed(
    feature: str,
    name: str,
    value: float,
    save_dir: pl.Path,
    ldd: pd.DataFrame,
) -> AMData:
    data = AMData().load(
        directories=[save_dir],
        features=[feature],
        name=name,
    )
    array = data.array
    meta = data.meta

    selection = (ldd["waterbody_id"] > 0) & (~ldd["waterbody_out"])
    array[:, selection, :] = value

    data = AMData(meta=meta, array=array)
    return data


def _correct_replace(
    feature: str,
    name: str,
    save_dir: pl.Path,
    ldd: pd.DataFrame,
    replacement_feature: str,
) -> AMData:
    data = AMData().load(
        directories=[save_dir],
        features=[feature],
        name=name,
    )
    array = data.array
    meta = data.meta

    data = AMData().load(
        directories=[save_dir],
        features=[replacement_feature],
        name=name,
    )
    replacement = data.array

    selection = (ldd["waterbody_id"] > 0) & (~ldd["waterbody_out"])
    array[:, selection, :] = replacement[:, selection, :]

    data = AMData(meta=meta, array=array)
    return data


def _correct_flux_mean(
    feature: str,
    name: str,
    save_dir: pl.Path,
    ldd: pd.DataFrame,
) -> AMData:
    return _correct_fixed(
        feature=feature,
        name=name,
        value=0.0,
        save_dir=save_dir,
        ldd=ldd,
    )


def correct_data(
    prepare_dir: pl.Path,
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    fixed_features: dict[str, float] = {},
    replace_features: dict[str, str] = {},
    patterns: list[pl.Path] | None = None,
    verbose: int = 1,
):

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    if len(save_dataset_dirs) == 0:
        return

    save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        if patterns is not None:
            if not any(str(p) in str(dataset_dir) for p in patterns):
                continue
        if verbose > 0:
            print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        features = [
            f.stem
            for f in save_dataset_dir.rglob("*.npz")
            if not f.is_symlink()
        ]
        features = sorted(set(features))

        flux_features = [f for f in features if f.endswith("_flux")]
        mean_features = [f for f in features if f.endswith("_mean")]

        subset = dataset_dir.parts[0]
        prepare_subset_dir = prepare_dir / subset
        cells_file = prepare_subset_dir / "cells.parquet"
        cells = pd.read_parquet(cells_file)
        ldd_file = prepare_subset_dir / "ldd.parquet"
        ldd = pd.read_parquet(ldd_file)

        stations = cells["station"].unique()
        stations = sorted(stations)

        for feature, value in fixed_features.items():
            feature_files = save_dataset_dir.rglob(f"{feature}.npz")
            feature_files = [f for f in feature_files if not f.is_symlink()]
            feature_files = sorted(feature_files)
            if len(feature_files) == 0:
                continue

            array_out = out_dataset_dir / f"{feature}.npz"
            meta_out = out_dataset_dir / f"{feature}_meta.json"
            if array_out.exists() and meta_out.exists():
                with np.load(array_out) as d:
                    if all(str(s) in d for s in stations):
                        if verbose > 0:
                            print(
                                f"{feature} for all stations exists, skipping"
                            )
                        continue

            station = stations[0]
            for station in stations:

                station_cells = cells[cells["station"] == station]
                station_ldd = ldd.loc[station_cells.index]

                data = _correct_fixed(
                    feature=feature,
                    name=str(station),
                    value=value,
                    save_dir=save_dataset_dir,
                    ldd=station_ldd,
                )
                data.save(
                    directory=out_dataset_dir,
                    name=str(station),
                )

        for feature, replacement_feature in replace_features.items():
            feature_files = save_dataset_dir.rglob(f"{feature}.npz")
            feature_files = [f for f in feature_files if not f.is_symlink()]
            feature_files = sorted(feature_files)
            if len(feature_files) == 0:
                continue

            array_out = out_dataset_dir / f"{feature}.npz"
            meta_out = out_dataset_dir / f"{feature}_meta.json"
            if array_out.exists() and meta_out.exists():
                with np.load(array_out) as d:
                    if all(str(s) in d for s in stations):
                        if verbose > 0:
                            print(
                                f"{feature} for all stations exists, skipping"
                            )
                        continue

            station = stations[0]
            for station in stations:

                station_cells = cells[cells["station"] == station]
                station_ldd = ldd.loc[station_cells.index]

                data = _correct_replace(
                    feature=feature,
                    name=str(station),
                    replacement_feature=replacement_feature,
                    save_dir=save_dataset_dir,
                    ldd=station_ldd,
                )
                data.save(
                    directory=out_dataset_dir,
                    name=str(station),
                )

        for feature in flux_features + mean_features:
            feature_files = save_dataset_dir.rglob(f"{feature}.npz")
            feature_files = [f for f in feature_files if not f.is_symlink()]
            feature_files = sorted(feature_files)
            if len(feature_files) == 0:
                continue

            array_out = out_dataset_dir / f"{feature}.npz"
            meta_out = out_dataset_dir / f"{feature}_meta.json"
            if array_out.exists() and meta_out.exists():
                with np.load(array_out) as d:
                    if all(str(s) in d for s in stations):
                        if verbose > 0:
                            print(
                                f"{feature} for all stations exists, skipping"
                            )
                        continue

            station = stations[0]
            for station in stations:

                station_cells = cells[cells["station"] == station]
                station_ldd = ldd.loc[station_cells.index]

                data = _correct_flux_mean(
                    feature=feature,
                    name=str(station),
                    save_dir=save_dataset_dir,
                    ldd=station_ldd,
                )
                data.save(
                    directory=out_dataset_dir,
                    name=str(station),
                )

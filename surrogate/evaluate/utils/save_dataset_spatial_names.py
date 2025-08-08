import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def save_dataset_spatial_names(
    prepare_dir: pl.Path,
    data_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    subset_name: str | None = None,
    spinup: int = 0,
    subset_patterns: list[str] | None = None,
    map_waterbodies: bool = False,
    force_output: bool = True,
) -> None:

    cells_file = prepare_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)

    ldd_file = prepare_dir / "ldd.parquet"
    ldd = pd.read_parquet(ldd_file)

    data_dataset_dirs = data_dir.rglob(f"{dataset}/")
    data_dataset_dirs = sorted(data_dataset_dirs)

    # data_dataset_dir = data_dataset_dirs[0]
    for data_dataset_dir in data_dataset_dirs:
        dataset_dir = data_dataset_dir.relative_to(data_dir)

        if subset_patterns is not None:
            skip = True
            for subset_pattern in subset_patterns:
                if dataset_dir.match(subset_pattern):
                    skip = False
                    break
            if skip:
                continue

        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        subset_cells = cells
        subset_ldd = ldd
        if subset_name is not None:
            subset = dataset_dir.parts[-2]
            subsets = cells[subset_name].astype(str)
            subset_sel = subsets == subset
            subset_cells = cells.loc[subset_sel]
            subset_ldd = ldd.loc[cells.index]

        feature_files = data_dataset_dir.rglob("*.npz")
        feature_files = sorted(feature_files)
        if len(feature_files) == 0:
            continue

        namess = []
        for feature_file in feature_files:
            with np.load(feature_file) as data:
                names = data.keys()
                namess += list(names)
        names = list(set(namess))
        names = sorted(names)

        features = [f.stem for f in feature_files]
        features = sorted(set(features))

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = out_dataset_dir / f"{feature}_sp.csv"
            if plot_file.exists() and not force_output:
                print("Already done")
                continue

            plot_dfs = {}

            for name in names:
                print(f"name: {name}")

                data = AMData().load(
                    directories=[data_dataset_dir],
                    features=[feature],
                    name=name,
                )
                array = data.array[..., 0]
                meta = data.meta

                if array.ndim == 1:
                    array = array[None, ...]

                assert not np.isnan(array).any(), "array has NaN values"

                if map_waterbodies:
                    # Map waterbody output over waterbody area
                    out_ldd = subset_ldd.loc[meta["samples"]]
                    out_ldd = out_ldd.loc[subset_ldd["waterbody_out"]]
                    for out_index, waterbody_id in out_ldd[
                        "waterbody_id"
                    ].items():
                        if out_index not in meta["samples"]:
                            continue
                        out_sel = meta["samples"] == out_index
                        waterbody_ldd = subset_ldd.loc[
                            subset_ldd["waterbody_id"] == waterbody_id
                        ]
                        waterbody_sel = np.isin(
                            meta["samples"], waterbody_ldd.index
                        )
                        array[:, waterbody_sel] = array[:, out_sel]

                if spinup is not None:
                    array = array[spinup:, ...]

                plot_df = {
                    "mean": np.mean(array, axis=0),
                    "median": np.median(array, axis=0),
                    "lat": subset_cells.loc[meta["samples"], "lat"],
                    "lon": subset_cells.loc[meta["samples"], "lon"],
                }
                plot_df = pd.DataFrame(plot_df)
                plot_df["name"] = name

                assert (
                    not plot_df.isna().values.any()
                ), "plot_df has NaN values"

                plot_dfs[name] = plot_df

            plot_df = pd.concat(plot_dfs.values(), ignore_index=True)
            plot_file.parent.mkdir(parents=True, exist_ok=True)
            plot_df.to_csv(plot_file, index=False)

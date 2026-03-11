import pathlib as pl
from typing import Sequence
import warnings

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def calc_kge(true, predicted, is_anomaly=False):
    r = np.corrcoef(true, predicted)[0, 1]
    alpha = np.std(predicted) / np.std(true)
    beta = np.mean(predicted) / np.mean(true)
    if is_anomaly:
        beta = 1
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return (kge, r, alpha, beta)


def save_performance(
    data_dir: pl.Path,
    setup_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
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

        setup_dataset_dir = setup_dir / dataset_dir
        out_dataset_dir = out_dir / dataset_dir

        features = []
        names = []

        feature_files = data_dataset_dir.rglob("*.npz")
        feature_files = sorted(
            [f for f in feature_files if not f.is_symlink()]
        )
        features += [f.stem for f in feature_files]

        for feature_file in feature_files:
            with np.load(feature_file) as npz:
                names += list(npz.keys())

        feature_files = data_dataset_dir.rglob("*.npy")
        feature_files = sorted(
            [f for f in feature_files if not f.is_symlink()]
        )
        features += [f.stem for f in feature_files]

        features = sorted(set(features))
        if len(names) == 0:
            names = [None]

        if len(features) == 0:
            continue

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            performance_out = out_dataset_dir / f"{feature}_perf.csv"
            if performance_out.exists() and not force_output:
                print("Exists, skipping")
                continue

            performances = {}

            for name in names:

                data = AMData().load(
                    directories=[data_dataset_dir],
                    features=[feature],
                    name=name,
                )
                data_array = data.array[..., 0]
                meta = data.meta
                del data

                data = AMData().load(
                    directories=[setup_dataset_dir],
                    features=[feature],
                    name=name,
                )
                setup_array = data.array[..., 0]
                del data

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    kges = [
                        calc_kge(setup_array[:, i], data_array[:, i])
                        for i in range(setup_array.shape[1])
                    ]
                rs = [k[1] for k in kges]
                alphas = [k[2] for k in kges]
                betas = [k[3] for k in kges]
                kges = [k[0] for k in kges]

                performance = {
                    "sample": meta["samples"],
                    "kge": kges,
                    "r": rs,
                    "alpha": alphas,
                    "beta": betas,
                }
                performances[name] = performance

            performance_dfs = []
            for name, performance in performances.items():
                performance = pd.DataFrame(performance)
                if name is not None:
                    performance["name"] = name
                performance_dfs.append(performance)
            performance = pd.concat(performance_dfs, ignore_index=True)

            performance_out.parent.mkdir(parents=True, exist_ok=True)
            performance.to_csv(performance_out, index=False)

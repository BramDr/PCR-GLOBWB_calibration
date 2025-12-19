import pathlib as pl
from typing import Sequence

import numpy as np

from utils.data.AMData import AMData
from evaluate.utils.SaveDatasetFunction import SaveDatasetFunction


def save_dataset(
    data_dir: pl.Path,
    dataset: str,
    functions: Sequence[SaveDatasetFunction],
    patterns: Sequence[pl.Path] | None = None,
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

        for f in functions:
            f.start_dataset(dataset_dir=dataset_dir)

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            for f in functions:
                f.start_feature(feature=feature)

            if all(f.exists() for f in functions):
                print("Exists, skipping")
                continue

            for name in names:

                for f in functions:
                    f.start_name(name=name)

                data = AMData().load(
                    directories=[data_dataset_dir],
                    features=[feature],
                    name=name,
                )
                array = data.array[..., 0]
                meta = data.meta
                del data

                assert not np.isnan(array).any(), "array has NaN values"

                if array.ndim == 1:
                    array = array[None, ...]

                for f in functions:
                    f.process(array=array, meta=meta)

                for f in functions:
                    f.end_name()

            for f in functions:
                f.end_feature()

        for f in functions:
            f.end_dataset()

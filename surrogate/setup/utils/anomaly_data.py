import pathlib as pl

import pandas as pd
import numpy as np

from utils.data.AMData import AMData


def anomaly_data(
    save_dir: pl.Path,
    input_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    patterns: list[pl.Path] | None = None,
    verbose: int = 1,
):

    features_file = input_dir / f"features_{dataset}.csv"
    features = pd.read_csv(features_file, na_filter=False)
    features = features.replace({np.nan: ""})

    features = features.loc[features["source"] == "anomaly"]
    features = features["feature"].to_list()
    features = sorted(features)

    if len(features) == 0:
        print(f"No anomaly features found for {dataset}.")
        return

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        if patterns is not None:
            if not any(str(p) in str(dataset_dir) for p in patterns):
                continue
        if verbose > 0:
            print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        feature = features[0]
        for feature in features:
            if verbose > 0:
                print(f"feature: {feature}")

            base_feature = feature.replace("_anomaly", "")

            has_names = False
            names = [None]
            base_feature_files = save_dataset_dir.rglob(f"{base_feature}*.npz")
            base_feature_files = sorted(base_feature_files)
            if len(base_feature_files) > 0:
                has_names = True
                names = []
                for base_feature_file in base_feature_files:
                    with np.load(base_feature_file) as data:
                        names += list(data.keys())
                names = sorted(set(names))

            # Check if exists
            if not has_names:
                feature_out = out_dataset_dir / f"{feature}.npy"
                if feature_out.exists():
                    if verbose > 0:
                        print(f"{feature_out} exists, skipping")
                    continue
            else:
                feature_out = out_dataset_dir / f"{feature}.npz"
                if feature_out.exists():
                    with np.load(feature_out) as d:
                        if all(m in d for m in names):
                            if verbose > 0:
                                print(f"{feature_out} exists, skipping")
                            continue

            for name in names:

                data = AMData().load(
                    directories=[save_dataset_dir],
                    features=[base_feature],
                    name=name,
                )
                print(data)

                array = data.array
                prepend = array[[0], ...].copy()
                array = np.diff(array, axis=0, prepend=prepend)
                array = array - np.mean(array, axis=0, keepdims=True)
                array = array.astype(np.float32)

                meta = data.meta.copy()
                meta["features"] = [feature]

                data = AMData(meta=meta, array=array)
                data.save(
                    directory=out_dataset_dir,
                    verbose=verbose - 1,
                    name=name,
                )

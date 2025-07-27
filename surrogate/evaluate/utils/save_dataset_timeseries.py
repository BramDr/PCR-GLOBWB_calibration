import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def save_dataset_timeseries(
    data_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    subset_patterns: list[str] | None = None,
    force_output: bool = True,
) -> None:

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

        features = [
            f.stem
            for f in data_dataset_dir.rglob("*.npy")
            if not f.is_symlink()
        ]
        features = sorted(set(features))

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = out_dataset_dir / f"{feature}_ts.csv"
            if plot_file.exists() and not force_output:
                print("Already done")
                continue

            data = AMData().load(
                directories=[data_dataset_dir], features=[feature]
            )
            array = data.array[..., 0]
            meta = data.meta

            assert not np.isnan(array).any(), "array has NaN values"

            plot_df = {
                "median": np.median(array, axis=1),
                "q25": np.quantile(array, 0.25, axis=1),
                "q75": np.quantile(array, 0.75, axis=1),
                "mean": np.mean(array, axis=1),
                "std": np.std(array, axis=1),
                "date": meta["dates"],
            }
            plot_df = pd.DataFrame(plot_df)

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            plot_file.parent.mkdir(parents=True, exist_ok=True)
            plot_df.to_csv(plot_file, index=False)

import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData

setup_dir = pl.Path("../../../setup/reservoir/saves")
data_dir = pl.Path("../../../predict/routing/saves_reservoir")
out_dir = pl.Path("saves_reservoir")
dataset = "output"

data_dataset_dirs = data_dir.rglob(f"{dataset}/")
data_dataset_dirs = sorted(data_dataset_dirs)

data_dataset_dir = data_dataset_dirs[0]
for data_dataset_dir in data_dataset_dirs:
    dataset_dir = data_dataset_dir.relative_to(data_dir)

    print(f"dataset_dir: {dataset_dir}")

    setup_dataset_dir = setup_dir / dataset_dir.parts[0] / "input"
    out_dataset_dir = out_dir / dataset_dir

    features = [f.stem for f in data_dataset_dir.rglob("*.npy")]
    features = sorted(set(features))

    feature = features[0]
    for feature in features:
        if not feature.endswith("_mean") and not feature.endswith("_flux"):
            continue
        print(f"feature: {feature}")

        data = AMData().load(
            directories=[setup_dataset_dir], features=["routing_area_sum_agg"]
        )
        area = data.array[..., 0]

        data = AMData().load(
            directories=[data_dataset_dir], features=[feature]
        )
        array = data.array[..., 0]
        meta = data.meta

        assert not np.isnan(array).any(), "array has NaN values"

        if feature.endswith("_mean"):
            array = array * (area / 86400)
        else:
            array = array * (86400 / area)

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

        feature_new = feature
        feature_new = feature_new.replace("_mean", "_cflux")
        feature_new = feature_new.replace("_flux", "_cmean")
        plot_file = out_dataset_dir / f"{feature_new}_ts.csv"
        plot_file.parent.mkdir(parents=True, exist_ok=True)
        plot_df.to_csv(plot_file, index=False)

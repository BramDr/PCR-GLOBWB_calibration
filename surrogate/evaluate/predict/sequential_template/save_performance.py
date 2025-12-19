import pathlib as pl
import warnings

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def calc_kge(true, predicted):
    r = np.corrcoef(true, predicted)[0, 1]
    alpha = np.std(predicted) / np.std(true)
    beta = np.mean(predicted) / np.mean(true)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return (kge, r, alpha, beta)


setup_dir = pl.Path("../../../setup/{setup_subdir}/saves/test")
predict_dir = pl.Path("../../../predict/{train_subdir}/saves/test")
out_dir = pl.Path("saves/test")
dataset = "output"

predict_dataset_dirs = predict_dir.rglob(f"{dataset}/")
predict_dataset_dirs = sorted(predict_dataset_dirs)

predict_dataset_dir = predict_dataset_dirs[0]
for predict_dataset_dir in predict_dataset_dirs:
    dataset_dir = predict_dataset_dir.relative_to(predict_dir)

    print(f"dataset_dir: {dataset_dir}")

    parts = dataset_dir.parts
    setup_dataset_dir = setup_dir / dataset_dir.name
    out_dataset_dir = out_dir / "/".join(parts[:-1])

    features = [
        f.stem
        for f in predict_dataset_dir.rglob("*.npy")
        if not f.is_symlink()
    ]
    features = sorted(set(features))

    performances = []

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        data = AMData().load(
            directories=[predict_dataset_dir], features=[feature]
        )
        predict_array = data.array[..., 0]
        meta = data.meta

        data = AMData().load(
            directories=[setup_dataset_dir], features=[feature]
        )
        setup_array = data.array[..., 0]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            kges = [
                calc_kge(setup_array[:, i], predict_array[:, i])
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
        performance = pd.DataFrame(performance)
        performance["feature"] = feature
        performances.append(performance)

    performance = pd.concat(performances, ignore_index=True)

    performance_out = out_dataset_dir / "performance.csv"
    performance_out.parent.mkdir(parents=True, exist_ok=True)
    performance.to_csv(performance_out, index=False)

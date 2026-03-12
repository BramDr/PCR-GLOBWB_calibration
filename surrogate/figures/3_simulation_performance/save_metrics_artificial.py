import pathlib as pl

import pandas as pd
import numpy as np

from utils.data.AMData import AMData
from figures.simulation_performance.utils.calc_kge import calc_kge


setup_dir = pl.Path("../../predict/worldwide/surrogate/{model}/saves/test")
predict_dir = pl.Path(
    "../../predict/worldwideArtificial/surrogate/{model}/saves/test"
)
out_dir = pl.Path("saves_artificial")
dataset = "output"
spinup = 1024

model_features = {
    "landsurface": [
        "evapotranspiration",
        "snow_water_equivalent_active",
        "total_water_thickness_anomaly",
        "upper_storage_anomaly",
    ],
    "routing": [
        "discharge_flux",
    ],
}

model, features = next(iter(model_features.items()))
for model, features in model_features.items():
    print(f"model: {model}")

    setup_model_dir = str(setup_dir).format(model=model)
    setup_model_dir = pl.Path(setup_model_dir)
    predict_model_dir = str(predict_dir).format(model=model)
    predict_model_dir = pl.Path(predict_model_dir)

    setup_dataset_dirs = setup_model_dir.rglob(f"{dataset}/")
    setup_dataset_dirs = sorted(setup_dataset_dirs)

    setup_dataset_dir = setup_dataset_dirs[0]
    for setup_dataset_dir in setup_dataset_dirs:
        dataset_dir = setup_dataset_dir.relative_to(setup_model_dir)
        print(f"dataset_dir: {dataset_dir}")

        predict_dataset_dir = predict_model_dir / dataset
        out_dataset_dir = out_dir / dataset_dir

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            performance_out = out_dataset_dir / f"{feature}_metrics.csv"
            if performance_out.exists():
                print("Exists, skipping")
                continue

            data = AMData().load(
                directories=[predict_dataset_dir],
                features=[feature],
            )
            predict_array = data.array[..., 0]
            predict_array = predict_array[spinup:, ...]
            meta = data.meta
            del data

            data = AMData().load(
                directories=[setup_dataset_dir],
                features=[feature],
            )
            setup_array = data.array[..., 0]
            setup_array = setup_array[spinup:, ...]
            del data

            mean = setup_array.mean(axis=0)
            minmax = setup_array.max(axis=0) - setup_array.min(axis=0)
            es = setup_array - predict_array
            aes = abs(es)
            mses = (es**2).mean(axis=0)
            rmses = mses**0.5
            maes = aes.mean(axis=0)
            mes = es.mean(axis=0)
            kges = [
                calc_kge(
                    setup_array[:, i],
                    predict_array[:, i],
                    is_anomaly="anomaly" in feature,
                )
                for i in range(setup_array.shape[1])
            ]
            rs = np.array([k[1] for k in kges])
            alphas = np.array([k[2] for k in kges])
            betas = np.array([k[3] for k in kges])
            kges = np.array([k[0] for k in kges])

            performance = {
                "sample": meta["samples"],
                "kge": kges,
                "r": rs,
                "alpha": alphas,
                "beta": betas,
                "mse": mses,
                "rmse": rmses,
                "mae": maes,
                "me": mes,
                "mean": mean,
                "minmax": minmax,
            }
            performance = pd.DataFrame(performance)

            performance_out.parent.mkdir(parents=True, exist_ok=True)
            performance.to_csv(performance_out, index=False)

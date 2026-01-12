import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData


def calc_kge(true, predicted):
    r = np.corrcoef(true, predicted)[0, 1]
    alpha = np.std(predicted) / np.std(true)
    beta = np.mean(predicted) / np.mean(true)
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)
    return (kge, r, alpha, beta)


setup_dir = pl.Path(
    "../../../predict/worldwide/surrogate/landsurface/saves/test"
)
predict_dir = pl.Path(
    "../../../predict/worldwideArtificial/surrogate/landsurface/saves/test"
)
out_dir = pl.Path("saves/artificial")
functions_subdir = pl.Path("functions")
dataset = "output"

setup_functions_dir = setup_dir / functions_subdir
functions = setup_functions_dir.iterdir()
functions = [d.stem for d in functions if d.is_dir()]
functions = sorted(functions)

predict_dataset_dirs = predict_dir.rglob(f"{dataset}/")
predict_dataset_dirs = sorted(predict_dataset_dirs)

predict_dataset_dir = predict_dataset_dirs[0]
for predict_dataset_dir in predict_dataset_dirs:
    dataset_dir = predict_dataset_dir.relative_to(predict_dir)
    print(f"dataset_dir: {dataset_dir}")

    features = predict_dataset_dir.rglob("*.npy")
    features = [f.stem for f in features]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        data = AMData().load(
            directories=[predict_dataset_dir],
            features=[feature],
        )
        predict_array = data.array[..., 0]
        meta = data.meta
        del data

        function = functions[0]
        for function in functions:
            print(f"function: {function}")

            out_functions_dir = out_dir / dataset_dir.parent / functions_subdir
            out_function_dir = out_functions_dir / function
            out_dataset_dir = out_function_dir / dataset_dir.name

            performance_out = out_dataset_dir / f"{feature}_perf.csv"
            if performance_out.exists():
                print("Exists, skipping")
                continue

            setup_functions_dir = (
                setup_dir / dataset_dir.parent / functions_subdir
            )
            setup_function_dir = setup_functions_dir / function
            setup_dataset_dir = setup_function_dir / dataset_dir.name

            data = AMData().load(
                directories=[setup_dataset_dir],
                features=[feature],
            )
            setup_array = data.array[..., 0]
            del data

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

            performance_out.parent.mkdir(parents=True, exist_ok=True)
            performance.to_csv(performance_out, index=False)

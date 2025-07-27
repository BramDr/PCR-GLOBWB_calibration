import pathlib as pl
import pandas as pd
import numpy as np
import pickle as pkl
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

input_dir = pl.Path("../../input/transfer")
save_dir = pl.Path("saves")
function_dir = pl.Path("../../transfer/transfer/functions")
out_dir = pl.Path("saves")

features_file = input_dir / f"features_input.csv"
features_df = pd.read_csv(features_file, na_filter=False)
features_df = features_df.replace({np.nan: ""})

class_features = features_df.loc[features_df["classification"] != ""].copy()
class_features["classification_feature"] = (
    class_features["sector"] + "_classification"
)
class_features = {
    f: class_features.loc[class_features["classification_feature"] == f]
    for f in class_features["classification_feature"].unique()
}

input_parameter_dir = input_dir / "parameters"
limits_file = input_parameter_dir / "limits.csv"
limits = pd.read_csv(limits_file, index_col=0)

save_dataset_dirs = save_dir.rglob(f"input/")
save_dataset_dirs = sorted(save_dataset_dirs)

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    print(f"dataset_dir: {dataset_dir}")

    out_dataset_dir = out_dir / dataset_dir.parent / "functions"

    class_arrays = {}
    class_metas = {}
    for feature, class_feature_df in class_features.items():
        cfeatures = class_feature_df["feature"].values
        cvalues = class_feature_df["classification"].values

        arrays = []
        for cfeature in cfeatures:
            data = AMData().load(
                directories=[save_dataset_dir], features=[cfeature]
            )
            array = data.array
            meta = data.meta
            assert not np.isnan(array).any()
            assert not (array < 0).any()
            assert not (array > 1).any()
            arrays.append(array)

        total = sum(arrays)
        arrays = [np.where(total > 0, a / total, 0) for a in arrays]
        arrays = [a * float(v) for a, v in zip(arrays, cvalues)]
        array = sum(arrays)

        class_arrays[feature] = array
        class_metas[feature] = meta

    functions = [d.stem for d in function_dir.iterdir() if d.is_dir()]
    functions = sorted(functions)

    function = functions[0]
    for function in functions:
        print(f"function: {function}")

        function_function_dir = function_dir / function
        out_function_dir = out_dataset_dir / function / "output"

        params = [
            f.stem.replace("_func", "")
            for f in function_function_dir.glob(f"*.pkl")
        ]
        params = sorted(params)

        param = params[0]
        for param in params:
            print(f"param: {param}")

            param_min = limits.loc[param, "min"]
            param_max = limits.loc[param, "max"]

            instance_file = function_function_dir / f"{param}_func.pkl"
            with open(instance_file, "rb") as f:
                instance = pkl.load(f)

            features = instance.features

            arrays = []
            meta = None

            feature = features[0]
            for feature in features:

                if feature in class_arrays:
                    array = class_arrays[feature]
                    meta = class_metas[feature]
                    assert not np.isnan(array).any()
                    arrays.append(array)

                else:
                    data = AMData().load(
                        directories=[save_dataset_dir], features=[feature]
                    )
                    array = data.array
                    meta = data.meta
                    assert not np.isnan(array).any()
                    arrays.append(array)

            meta["features"] = [param]

            param_array_norm = instance(arrays)
            assert not (param_array_norm < 0).any()
            assert not (param_array_norm > 1).any()

            param_array = (
                param_min + (param_max - param_min) * param_array_norm
            )
            assert not np.isnan(param_array).any()

            # plt.hist(param_array.flatten(), bins=32)
            # plt.xlim(param_min, param_max)
            # plt.title(param)
            # plt.show()

            param_data = AMData(meta=meta, array=param_array)
            param_data.save(directory=out_function_dir)

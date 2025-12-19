import pathlib as pl
import pandas as pd
import numpy as np
import pickle as pkl
import matplotlib.pyplot as plt

from utils.data.AMData import AMData

prepare_dir = pl.Path("../../prepare/input")
input_dir = pl.Path("../input/transfer")
save_dir = pl.Path("../world/saves")
functions_dir = pl.Path("functions")
out_dir = pl.Path("saves_world")

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

input_parameter_dir = prepare_dir / "parameters"
limits_file = input_parameter_dir / "limits.csv"
limits = pd.read_csv(limits_file, index_col=0)

functions = [d.stem for d in functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    functions_function_dir = functions_dir / function
    parameters = functions_function_dir.glob(f"*.pkl")
    parameters = [p.stem.replace("_func", "") for p in parameters]
    parameters = sorted(parameters)

    parameter = parameters[0]
    for parameter in parameters:
        print(f"parameter: {parameter}")

        parameter_min = limits.loc[parameter, "min"]
        parameter_max = limits.loc[parameter, "max"]

        functions_function_dir = functions_dir / function
        instance_file = functions_function_dir / f"{parameter}_func.pkl"
        with open(instance_file, "rb") as f:
            instance = pkl.load(f)

        features = instance.features

        arrays = []
        meta = None

        feature = features[0]
        for feature in features:
            save_dataset_dir = save_dir / "input"
            data = AMData().load(
                directories=[save_dataset_dir],
                features=[feature],
            )
            array = data.array
            meta = data.meta
            del data

            assert not np.isnan(array).any()
            arrays.append(array)

        meta["features"] = [parameter]

        param_array_norm = instance(arrays)
        assert not (param_array_norm < 0).any()
        assert not (param_array_norm > 1).any()

        param_array = (
            parameter_min + (parameter_max - parameter_min) * param_array_norm
        )
        assert not np.isnan(param_array).any()

        # plt.hist(param_array.flatten(), bins=32)
        # plt.xlim(param_min, param_max)
        # plt.title(param)
        # plt.show()

        out_functions_dir = out_dir / functions_dir
        out_function_dir = out_functions_dir / function
        out_dataset_dir = out_function_dir / "output"
        param_data = AMData(meta=meta, array=param_array)
        param_data.save(directory=out_dataset_dir)

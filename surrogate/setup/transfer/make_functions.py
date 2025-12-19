import pathlib as pl
import numpy as np
import pandas as pd
import pickle as pkl

from setup.transfer.utils.lin_fn import lin_fn
from setup.transfer.utils.ilin_fn import ilin_fn
from setup.transfer.utils.pow_fn import pow_fn
from setup.transfer.utils.ipow_fn import ipow_fn
from setup.transfer.utils.root_fn import root_fn
from setup.transfer.utils.iroot_fn import iroot_fn
from setup.transfer.utils.combined_fn import combined_fn
from utils.data.AMData import AMData


input_dir = pl.Path("../input/transfer")
save_dir = pl.Path("saves")
world_dir = pl.Path("../world/saves/input")
out_dir = pl.Path("functions")
dataset = "output"
seed = 19920223

functions = {
    "lin_lin": (
        lin_fn,
        lin_fn,
    ),
    "lin_ilin": (
        lin_fn,
        ilin_fn,
    ),
    "lin_pow": (lin_fn, pow_fn),
    "lin_ipow": (lin_fn, ipow_fn),
    "lin_root": (lin_fn, root_fn),
    "lin_iroot": (lin_fn, iroot_fn),
    "lin_lin_ilin": (
        lin_fn,
        lin_fn,
        ilin_fn,
    ),
    "lin_pow_ipow": (lin_fn, pow_fn, ipow_fn),
    "lin_root_iroot": (lin_fn, root_fn, iroot_fn),
}

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

feature_limits = {}

feature = in_features[0]
for feature in in_features:
    print(f"feature: {feature}")
    data = AMData().load(directories=[world_dir], features=[feature])
    array = data.array
    array_min = np.min(array)
    array_max = np.max(array)
    feature_limits[feature] = (array_min, array_max)

np.random.seed(seed)

parameter = out_features[0]
for parameter in out_features:
    print(f"parameter: {parameter}")

    function, classes = next(iter(functions.items()))
    for function, classes in functions.items():
        print(f"function: {function}")

        out_function_dir = out_dir / function
        function_out = out_function_dir / f"{parameter}_func.pkl"

        nparams = len(classes)
        weights = np.random.uniform(0.0, 1.0, nparams)
        weights /= np.sum(weights)
        exponents = np.random.randint(2, 4, nparams)
        bases = np.random.randint(2, 4, nparams)
        features = np.random.choice(in_features, nparams)
        limits = [feature_limits[f] for f in features]

        function_instance = combined_fn(
            classes=classes,
            features=features,
            limits=limits,
            weights=weights,
            exponents=exponents,
            bases=bases,
        )
        print(function_instance)

        function_out.parent.mkdir(parents=True, exist_ok=True)
        with open(function_out, "wb") as f:
            pkl.dump(function_instance, f)

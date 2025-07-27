import pathlib as pl
import numpy as np
import pandas as pd
import pickle as pkl

from setup.transfer.transfer.utils.lin_fn import lin_fn
from setup.transfer.transfer.utils.ilin_fn import ilin_fn
from setup.transfer.transfer.utils.pow_fn import pow_fn
from setup.transfer.transfer.utils.ipow_fn import ipow_fn
from setup.transfer.transfer.utils.root_fn import root_fn
from setup.transfer.transfer.utils.iroot_fn import iroot_fn
from setup.transfer.transfer.utils.combined_fn import combined_fn
from utils.data.AMData import AMData


input_dir = pl.Path("../../input/transfer")
save_dir = pl.Path("saves")
world_dir = pl.Path("../../world/saves/input")
out_dir = pl.Path("functions")
dataset = "output"
seed = 19920223

params = [
    "baseflow_exponent",
    "KSat1",
    "KSat2",
    "poreSizeBeta1",
    "poreSizeBeta2",
    "recessionCoeff",
    "degreeDayFactor",
    "snowWaterHoldingCap",
    "refreezingCoeff",
    "arnoBeta",
    "manningsN",
]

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

value_features = features_df.loc[features_df["classification"] == ""].copy()
value_features = value_features.drop(columns=["classification"])
for classification in class_features.keys():
    sector = classification.split("_")[0]
    class_df = {
        "sector": sector,
        "name": "classification",
        "postfix": "",
        "temporal": "",
        "spatial": "avg",
        "feature": classification,
        "units": "-",
    }
    class_df = pd.DataFrame([class_df])
    value_features = pd.concat(
        [value_features, class_df],
        ignore_index=True,
    )

features = value_features["feature"].values

feature_limits = {}

feature = features[0]
for feature in features:
    print(f"feature: {feature}")

    if "_classification" in feature:
        class_feature = class_features[feature]
        feature_limits[feature] = (
            np.int8(0),
            np.int8(class_feature["classification"].max()),
        )
        continue

    data = AMData().load(directories=[world_dir], features=[feature])
    array = data.array
    array_min = np.min(array)
    array_max = np.max(array)
    feature_limits[feature] = (array_min, array_max)

np.random.seed(seed)

param = params[0]
for param in params:
    print(f"param: {param}")

    function, classes = next(iter(functions.items()))
    for function, classes in functions.items():
        print(f"function: {function}")

        out_function_dir = out_dir / function
        function_out = out_function_dir / f"{param}_func.pkl"

        nparams = len(classes)
        weights = np.random.uniform(0.0, 1.0, nparams)
        weights /= np.sum(weights)
        exponents = np.random.randint(2, 4, nparams)
        bases = np.random.randint(2, 4, nparams)
        ffeatures = np.random.choice(features, nparams)
        ffeature_limits = [feature_limits[f] for f in ffeatures]

        function_instance = combined_fn(
            classes=classes,
            features=ffeatures,
            limits=ffeature_limits,
            weights=weights,
            exponents=exponents,
            bases=bases,
        )
        print(function_instance)

        function_out.parent.mkdir(parents=True, exist_ok=True)
        with open(function_out, "wb") as f:
            pkl.dump(function_instance, f)

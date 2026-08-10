import pathlib as pl

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from utils.data.AMData import AMData

setup_dir = pl.Path("../../setup/landsurface/saves")
limits_csv = pl.Path("../../prepare/input/parameters/limits.csv")
cells_parquet = pl.Path("../../prepare/landsurface/saves/cells.parquet")
out_dir = pl.Path("saves")
subset = "test"
dataset = "input"

n_neighbors = 30
threshold_frac = 0.15
features = {
    "arnoBeta": "forest_arno_beta",
    "baseflow_exponent": "groundwater_baseflow_exponent",
    "degreeDayFactor": "forest_degree_day_factor",
    "KSat1": "landSurface_upper_saturated_conductivity",
    "KSat2": "landSurface_lower_saturated_conductivity",
    "poreSizeBeta1": "landSurface_upper_poresize_beta",
    "poreSizeBeta2": "landSurface_lower_poresize_beta",
    "manningsN": "routing_mannings_n",
    "recessionCoeff": "groundwater_recession_coefficient",
}

setup_dir = setup_dir / subset / dataset

limits = pd.read_csv(limits_csv).set_index("parameter")

values = {}
samples = None
for feature_key, feature_value in features.items():
    print(f"feature: {feature_value}")
    data = AMData().load(directories=[setup_dir], 
                         features=[feature_value],
                         verbose=1,)
    array = data.array[..., 0]
    meta = data.meta
    samples = meta["samples"]
    assert np.all(array[0, ...] == array)
    values[feature_key] = array[0, ...]
values = pd.DataFrame(values, index=samples)

pairs = {}
parameter = next(iter(features.keys()))
for parameter in features.keys():
    print(f"parameter: {parameter}")

    confound = values.drop(columns=[parameter])
    z = (confound - confound.mean(axis=0)) / confound.std(axis=0)

    nn = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(z.values)
    dist, idx = nn.kneighbors(z.values)
    dist, idx = dist[:, 1:], idx[:, 1:]

    row_idx = np.arange(z.shape[0])
    target = values[parameter].values
    deltas = np.abs(target[idx] - target[:, None])
    best_col = np.argmax(deltas, axis=1)
    best_idx = idx[row_idx, best_col]
    best_dist = dist[row_idx, best_col]
    
    pair = pd.DataFrame(
        {
            "nn_from": values.index.values[row_idx],
            "nn_to": values.index.values[best_idx],
            "nn_distance": best_dist,
            "param_from": target[row_idx],
            "param_to": target[best_idx],
            "param_delta": target[best_idx] - target[row_idx],
        }
    )
    pair["parameter"] = parameter
    pairs[parameter] = pair
pair = pd.concat(pairs.values(), axis="rows", ignore_index=True)

# Drop symmetric duplicate pairs
key_min = np.minimum(pair["nn_from"], pair["nn_to"])
key_max = np.maximum(pair["nn_from"], pair["nn_to"])
pair["_key"] = list(zip(pair["parameter"], key_min, key_max))
pair = pair.drop_duplicates(subset="_key").drop(columns="_key")

pairs_out = out_dir / "pairs.csv"
pairs_out.parent.mkdir(parents=True, exist_ok=True)
pair.to_csv(pairs_out, index=False)

import pathlib as pl
import numpy as np
import pandas as pd

from utils.data.AMData import AMData

input_dir = pl.Path("../input/transfer")
prepare_dir = pl.Path("../../prepare/transfer/saves")
world_dir = pl.Path("../world/saves/input")
out_dir = pl.Path("saves")
dataset = "input"

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})
features = features["feature"].to_numpy(dtype=str)

cells_file = prepare_dir / f"cells.parquet"
cells = pd.read_parquet(cells_file)

subsets = cells["subset"].unique()
subsets = sorted(subsets)

feature = features[0]
for feature in features:
    print(f"feature: {feature}")

    data = AMData().load(
        directories=[world_dir],
        features=[feature],
    )
    array = data.array
    meta = data.meta

    subset = subsets[0]
    for subset in subsets:
        print(f"subset: {subset}")

        subset_cells = cells.loc[cells["subset"] == subset]

        samples = np.array(meta["samples"])
        samples_sel = np.isin(samples, subset_cells.index)

        array_sel = array[samples_sel]
        meta_sel = meta.copy()
        meta_sel["samples"] = samples[samples_sel].tolist()

        data_sel = AMData(meta=meta_sel, array=array_sel)

        out_subset_dir = out_dir / subset
        out_dataset_dir = out_subset_dir / dataset
        data_sel.save(directory=out_dataset_dir)

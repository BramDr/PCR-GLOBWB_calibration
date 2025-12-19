import pathlib as pl
import pandas as pd
import numpy as np

from utils.data.AMData import AMData

input_dir = pl.Path("../../input/transfer")
prepare_dir = pl.Path("../../../prepare/subbasins/saves")
world_dir = pl.Path("../../transfer/saves_world")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
dataset = "output"

features_file = input_dir / f"features_{dataset}.csv"
features = pd.read_csv(features_file, na_filter=False)
features = features.replace({np.nan: ""})
features = features["feature"].values

world_functions_dir = world_dir / functions_subdir
functions = [d.stem for d in world_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

stations_file = prepare_dir / f"stations.parquet"
stations = pd.read_parquet(stations_file)

subsets = stations["subset"].unique()
subsets = sorted(subsets)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    feature = features[-1]
    for feature in features:
        print(f"feature: {feature}")

        world_functions_dir = world_dir / functions_subdir
        world_function_dir = world_functions_dir / function
        data = AMData().load(
            directories=[world_function_dir], features=[feature]
        )
        array = data.array
        meta = data.meta

        subset = subsets[0]
        for subset in subsets:
            print(f"subset: {subset}")

            prepare_subset_dir = prepare_dir / subset
            cells_file = prepare_subset_dir / f"cells.parquet"
            cells = pd.read_parquet(cells_file)

            station_ids = cells["station"].unique()
            station_ids = sorted(station_ids)

            station_id = station_ids[0]
            for station_id in station_ids:

                station_cells = cells.loc[cells["station"] == station_id]

                samples = np.array(meta["samples"])
                samples_sel = np.isin(samples, station_cells.index)
                array_sel = array[samples_sel]
                meta_sel = meta.copy()
                meta_sel["samples"] = samples[samples_sel].tolist()

                data_sel = AMData(meta=meta_sel, array=array_sel)

                out_subset_dir = out_dir / subset
                out_functions_dir = out_subset_dir / functions_subdir
                out_function_dir = out_functions_dir / function
                out_dataset_dir = out_function_dir / dataset
                data_sel.save(directory=out_dataset_dir, name=str(station_id))

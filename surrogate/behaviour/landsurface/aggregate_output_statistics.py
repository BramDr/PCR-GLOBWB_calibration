import pathlib as pl

import numpy as np
import pandas as pd

from utils.data.AMData import AMData

setup_dir = pl.Path("../../setup/landsurface/saves")
predict_dir = pl.Path("../../predict/landsurface/saves")
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"

output_features = [
    "evapotranspiration",
    "upper_storage_anomaly",
    "total_water_thickness_anomaly",
    "snow_water_equivalent_active",
]

sources = {
    "setup": setup_dir / subset / dataset,
    "predict": predict_dir / subset / dataset,
}

statss = {}
for source, source_dir in sources.items():
    print(f"source: {source}")

    for feature in output_features:
        print(f"feature: {feature}")

        data = AMData().load(directories=[source_dir], features=[feature], verbose=1,)
        array = data.array[..., 0]
        meta = data.meta

        mens = np.mean(array, axis=0)
        stds = np.std(array, axis=0)

        stats = pd.DataFrame(
                {
                    "sample": meta["samples"],
                    "mean": mens,
                    "std": stds,
                }
            )
        stats["feature"] = feature
        stats["source"] = source
        statss[(source, feature)] = stats
stats = pd.concat(statss.values(), ignore_index=True)
stats = stats.set_index(["source", "feature", "sample"])

stats = stats.astype({"mean": "float32", "std": "float32"})

stats_out = out_dir / "stats.parquet"
stats_out.parent.mkdir(parents=True, exist_ok=True)
stats.to_parquet(stats_out)

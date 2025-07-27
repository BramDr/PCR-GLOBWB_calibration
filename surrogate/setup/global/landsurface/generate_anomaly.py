import pathlib as pl

import numpy as np

from utils.data.AMData import AMData

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
features = [
    "total_water_thickness",
    "snow_water_equivalent",
    "upper_storage",
]

feature = features[0]
for feature in features:
    print(f"feature: {feature}")

    anomaly = f"{feature}_anomaly"

    feature_files = save_dir.rglob(f"{feature}.npy")
    feature_files = sorted(feature_files)

    feature_file = feature_files[0]
    for feature_file in feature_files:
        save_dataset_dir = feature_file.parent
        print(f"save_dataset_dir: {save_dataset_dir}")

        data = AMData().load(
            directories=[save_dataset_dir], features=[feature]
        )
        print(data)

        array = data.array
        array_prepend = array[0, ...].copy()
        array_anomaly = np.diff(
            array, axis=0, prepend=array_prepend[None, ...]
        )

        meta = data.meta.copy()
        meta["features"] = [anomaly]

        data = AMData(meta=meta, array=array_anomaly)

        out_dataset_dir = save_dataset_dir
        data.save(out_dataset_dir)

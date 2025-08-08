import pathlib as pl
import json

import numpy as np

from utils.data.AMData import AMData

save_dirs = [
    (pl.Path("transfer/saves"), None),
    (pl.Path("landsurface/saves"), pl.Path("functions/")),
    (pl.Path("routing/saves"), pl.Path("functions/")),
]
out_base_dir = pl.Path(".")
datasets = ["input", "output"]

save_dir, pattern = save_dirs[0]
for save_dir, pattern in save_dirs:
    print(f"save_dir: {save_dir}")

    out_dir = (
        out_base_dir
        / f"{save_dir.parts[0]}_combined"
        / "/".join(save_dir.parts[1:])
    )

    dataset = datasets[0]
    for dataset in datasets:
        print(f"dataset: {dataset}")

        save_dataset_dirs = save_dir.rglob(f"{dataset}/")
        save_dataset_dirs = sorted(save_dataset_dirs)

        save_dataset_dir = save_dataset_dirs[0]
        for save_dataset_dir in save_dataset_dirs:
            dataset_dir = save_dataset_dir.relative_to(save_dir)
            if pattern is not None:
                if str(pattern) not in str(dataset_dir):
                    continue
            print(f"dataset_dir: {dataset_dir}")

            out_dataset_dir = out_dir / dataset_dir

            feature_files = save_dataset_dir.rglob("*.npz")
            feature_files = sorted(feature_files)
            if len(feature_files) == 0:
                feature_files = save_dataset_dir.rglob("*.npy")
                feature_files = sorted(feature_files)

            if len(feature_files) == 0:
                print(f"No feature files found in {save_dataset_dir}.")
                continue

            names = [None]
            if feature_files[0].suffix == ".npz":
                names = []
                for feature_file in feature_files:
                    with np.load(feature_file) as data:
                        names += list(data.keys())
                names = sorted(set(names))

            features = [f.stem for f in feature_files]
            features = sorted(set(features))

            # Sort features by date length
            features_mapping = {}

            feature = features[0]
            for feature in features:
                array_files = save_dataset_dir.rglob(f"{feature}.npz")
                array_files = sorted(array_files)
                if names[0] is None:
                    array_files = save_dataset_dir.rglob(f"{feature}.npy")
                    array_files = sorted(array_files)

                array_file = array_files[0]
                if array_file.suffix == ".npy":
                    array = np.load(array_file)
                elif array_file.suffix == ".npz":
                    with np.load(array_file) as data:
                        name = list(data.keys())[0]
                        array = data[name]

                length = 0
                if array.ndim > 1:
                    length = array.shape[0]

                if length not in features_mapping:
                    features_mapping[length] = []
                features_mapping[length].append(feature)

            name = names[0]
            for name in names:
                print(f"name: {name}")

                length, subfeatures = next(iter(features_mapping.items()))
                for length, subfeatures in features_mapping.items():
                    print(f"length: {length}")

                    arrays = []
                    metas = []

                    subfeature = subfeatures[0]
                    for subfeature in subfeatures:

                        data = AMData()
                        meta_files = data._find_meta_files(
                            directory=save_dataset_dir,
                            feature=subfeature,
                        )
                        array_files = data._find_array_files(
                            directory=save_dataset_dir,
                            feature=subfeature,
                        )

                        feature_metas = []
                        feature_arrays = []
                        for meta_file, array_file in zip(
                            meta_files, array_files
                        ):
                            if name is not None:
                                with open(meta_file.resolve(), "r") as file:
                                    meta = json.load(file)
                                if name not in meta.keys():
                                    continue

                            meta = data._load_meta(
                                meta_file=meta_file,
                                name=name,
                            )
                            if "original_lons" in meta.keys():
                                meta.pop("original_lons")
                            if "original_lats" in meta.keys():
                                meta.pop("original_lats")
                            array = data._load_array(
                                array_file=array_file,
                                name=name,
                            )

                            # Adjust array shape
                            needed_dims = 2
                            if "dates" in meta.keys():
                                needed_dims += 1
                            if len(array.shape) < needed_dims:
                                array = np.expand_dims(array, -1)

                            if array.shape[-2] != len(meta["samples"]):
                                if array.shape[-2] == 1:
                                    new_shape = list(array.shape)
                                    new_shape[-2] = len(meta["samples"])
                                    array = np.broadcast_to(array, new_shape)
                                else:
                                    if "spatial_mapping" not in meta.keys():
                                        raise ValueError(
                                            "spatial_mapping must be in meta"
                                        )
                                    array = array[
                                        ..., meta["spatial_mapping"], :
                                    ]

                            feature_metas.append(meta)
                            feature_arrays.append(array)

                        array = np.concatenate(feature_arrays, axis=-2)
                        feature_metas[0]["samples"] = np.concatenate(
                            [meta["samples"] for meta in feature_metas]
                        )
                        meta = feature_metas[0]

                        if len(metas) > 1 or len(arrays) > 1:
                            meta, array = AMData.sort(
                                meta=meta,
                                array=array,
                            )

                        arrays.append(array)
                        metas.append(meta)

                    array = np.concatenate(arrays, axis=-1)
                    metas[0]["features"] = np.concatenate(
                        [meta["features"] for meta in metas]
                    )
                    meta = metas[0]

                    array = np.concatenate(arrays, axis=-1)
                    meta = metas[0].copy()
                    meta["features"] = [
                        str(meta["features"][0]) for meta in metas
                    ]

                    data = AMData(meta=meta, array=array)
                    print(data)

                    data.save_combined(
                        feature=f"combined_{length}",
                        directory=out_dataset_dir,
                        name=name,
                    )

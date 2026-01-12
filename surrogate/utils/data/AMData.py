from __future__ import annotations
from typing import Literal, Sequence
import glob
import pathlib as pl
import json
import pickle
import shutil as sh
import io
import zipfile
import warnings

import numpy as np


class AMData:

    @staticmethod
    def expand(array: np.ndarray, meta: dict) -> np.ndarray:

        # Expand samples
        if array.shape[-2] != len(meta["samples"]):
            if array.shape[-2] == 1:
                new_shape = list(array.shape)
                new_shape[-2] = len(meta["samples"])
                array = np.broadcast_to(array, new_shape)
            else:
                if "spatial_mapping" not in meta.keys():
                    raise ValueError("spatial_mapping must be in meta")
                array = array[..., meta["spatial_mapping"], :]

        # Expand dates
        if len(array.shape) > 2:
            if array.shape[-3] != len(meta["dates"]):
                if array.shape[-3] == 1:
                    new_shape = list(array.shape)
                    new_shape[-3] = len(meta["dates"])
                    array = np.broadcast_to(array, new_shape)
                else:
                    if "date_mapping" not in meta.keys():
                        raise ValueError("date_mapping must be in meta")
                    array = array[..., meta["date_mapping"], :, :]

        if "original_lons" in meta.keys():
            meta.pop("original_lons")
        if "original_lats" in meta.keys():
            meta.pop("original_lats")
        if "spatial_mapping" in meta.keys():
            meta.pop("spatial_mapping")
        if "original_dates" in meta.keys():
            meta.pop("original_dates")
        if "date_mapping" in meta.keys():
            meta.pop("date_mapping")

        return meta, array

    @staticmethod
    def sort(meta: dict, array: np.ndarray) -> tuple[dict, np.ndarray]:

        if len(meta["samples"]) != array.shape[-2]:
            raise ValueError(
                "array samples needs to be completely expanded before sorting"
            )

        sort_indices = np.argsort(meta["samples"])
        meta["samples"] = meta["samples"][sort_indices]

        array = array[..., sort_indices, :]

        return meta, array

    @staticmethod
    def concatenate(
        direction: Literal["sample", "date", "feature"],
        metas: Sequence[dict],
        arrays: Sequence[np.ndarray],
    ) -> tuple[dict, np.ndarray]:

        if len(metas) != len(arrays):
            raise ValueError("metas and arrays length should be equal")

        for meta, array in zip(metas, arrays):
            if len(meta["features"]) != array.shape[-1]:
                raise ValueError(
                    "array features needs to be completely expanded before concatenation"
                )
            if len(meta["samples"]) != array.shape[-2]:
                raise ValueError(
                    "array samples needs to be completely expanded before concatenation"
                )
            if len(array.shape) > 2:
                if len(meta["dates"]) != array.shape[-3]:
                    raise ValueError(
                        "array dates needs to be completely expanded before concatenation"
                    )

        if direction == "sample":
            array = np.concatenate(arrays, axis=-2)
            metas[0]["samples"] = np.concatenate(
                [meta["samples"] for meta in metas]
            )
            return metas[0], array

        elif direction == "date":
            array = np.concatenate(arrays, axis=0)
            metas[0]["dates"] = np.concatenate(
                [meta["dates"] for meta in metas]
            )
            return metas[0], array

        elif direction == "feature":
            array = np.concatenate(arrays, axis=-1)
            metas[0]["features"] = np.concatenate(
                [meta["features"] for meta in metas]
            )
            return metas[0], array

        else:
            raise ValueError(
                f"direction must be 'sample', 'date', or 'feature' not {direction}"
            )

    def __init__(
        self, meta: dict | None = None, array: np.ndarray | None = None
    ):
        self.meta = meta
        self.array = array

    def _find_meta_files(
        self,
        directory: pl.Path,
        feature: str,
        recursive: bool = True,
    ) -> list[pl.Path]:

        if recursive:
            # meta_files = [f for f in directory.rglob(f"{feature}_meta.json")]
            # meta_files += [f for f in directory.rglob(f"{feature}_meta.pkl")]
            meta_files = glob.glob(
                pathname=f"{str(directory)}/**/{feature}_meta.json",
                recursive=True,
            )
            meta_files += glob.glob(
                pathname=f"{str(directory)}/**/{feature}_meta.pkl",
                recursive=True,
            )
            meta_files = [pl.Path(f) for f in meta_files]

        else:
            meta_files = []
            meta_file = directory / f"{feature}_meta.json"
            if meta_file.exists():
                meta_files.append(meta_file)
            meta_file = directory / f"{feature}_meta.pkl"
            if meta_file.exists():
                meta_files.append(meta_file)

        if len(meta_files) == 0:
            raise FileNotFoundError(
                f"no meta files found for feature {feature} in {directory}"
            )

        suffix = None
        for meta_file in meta_files:
            if suffix is None:
                suffix = meta_file.suffix
                continue
            if suffix != meta_file.suffix:
                raise ValueError(
                    f"multiple meta suffixes found for the same feature: {suffix} {meta_file.suffix}"
                )

        return meta_files

    def _find_array_files(
        self,
        directory: pl.Path,
        feature: str,
        recursive: bool = True,
    ) -> list[pl.Path]:

        if recursive:
            # array_files = [f for f in directory.rglob(f"{feature}.npy")]
            # array_files += [f for f in directory.rglob(f"{feature}.npz")]
            array_files = glob.glob(
                pathname=f"{str(directory)}/**/{feature}.npy", recursive=True
            )
            array_files += glob.glob(
                pathname=f"{str(directory)}/**/{feature}.npz", recursive=True
            )
            array_files = [pl.Path(f) for f in array_files]

        else:
            array_files = []
            array_file = directory / f"{feature}.npy"
            if array_file.exists():
                array_files.append(array_file)
            array_file = directory / f"{feature}.npz"
            if array_file.exists():
                array_files.append(array_file)

        if len(array_files) == 0:
            raise FileNotFoundError(
                f"no array files found for feature {feature} in {directory}"
            )

        suffix = None
        for array_file in array_files:
            if suffix is None:
                suffix = array_file.suffix
                continue
            if suffix != array_file.suffix:
                raise ValueError(
                    f"multiple array suffixes found for the same feature: {suffix} {array_file.suffix}"
                )

        return array_files

    def _load_meta(
        self,
        meta_file: pl.Path,
        name: str | None = None,
    ) -> dict:

        if meta_file.suffix == ".pkl":
            with open(meta_file.resolve(), "rb") as file:
                meta = pickle.load(file)
        elif meta_file.suffix == ".json":
            with open(meta_file.resolve(), "r") as file:
                meta = json.load(file)

        if name is not None:
            dates = None
            original_dates = None
            date_mapping = None
            if "dates" in meta.keys():
                dates = meta["dates"]
            if "original_dates" in meta.keys():
                original_dates = meta["original_dates"]
            if "date_mapping" in meta.keys():
                date_mapping = meta["date_mapping"]

            if name not in meta.keys():
                raise ValueError(f"name {name} not found in meta {meta_file}")

            meta = meta[name]
            if dates is not None:
                meta["dates"] = dates
            if original_dates is not None:
                meta["original_dates"] = original_dates
            if date_mapping is not None:
                meta["date_mapping"] = date_mapping

        # Pop None values
        for key in list(meta.keys()):
            if meta[key] is None:
                meta.pop(key)

        # Convert all lists to arrays
        for key, value in meta.items():
            if not isinstance(value, list):
                continue
            meta[key] = np.asarray(value)

        return meta

    def _load_array(
        self, array_file: pl.Path, name: str | None = None
    ) -> np.ndarray:

        if array_file.suffix == ".npy":
            if name is not None:
                raise ValueError("name cannot be used with .npy files")
            array = np.load(array_file.resolve())
        elif array_file.suffix == ".npz":
            if name is None:
                raise ValueError("name must be used with .npz files")
            with np.load(array_file.resolve()) as data:
                array = data[name]

        assert not np.isnan(array).any()

        return array.astype(np.float32)

    def _check_meta_validity(self, array: np.ndarray, meta: np.ndarray):

        # Check samples
        if "samples" not in meta.keys():
            raise ValueError("samples must be in meta")

        # Check spatial mapping
        if len(meta["samples"]) != array.shape[-2] and array.shape[-2] != 1:
            if "spatial_mapping" not in meta.keys():
                raise ValueError(
                    f'spatial_mapping must be in meta [len(samples): {len(meta["samples"])} array.shape: {array.shape[-2]}]'
                )

            if len(meta["samples"]) != len(meta["spatial_mapping"]):
                raise ValueError(
                    f'samples length {len(meta["samples"])} and spatial_mapping length {len(meta["spatial_mapping"])} should be equal'
                )
            if meta["spatial_mapping"].min() < 0:
                raise ValueError(
                    f'spatial_mapping values {meta["spatial_mapping"].min()} should be greater than zero'
                )
            if meta["spatial_mapping"].max() > array.shape[-2]:
                raise ValueError(
                    f'spatial_mapping values {meta["spatial_mapping"].max()} should be less than array shape {array.shape[-2]}'
                )

        if "original_lons" in meta.keys():
            if len(meta["original_lons"]) != array.shape[-2]:
                print(meta["original_lons"])
                print(len(meta["original_lons"]), array.shape)
                raise ValueError(
                    "original_lons and array lons length should be equal"
                )
        if "original_lats" in meta.keys():
            if len(meta["original_lats"]) != array.shape[-2]:
                print(meta["original_lats"])
                print(len(meta["original_lats"]), array.shape)
                raise ValueError(
                    "original_lats and array lats length should be equal"
                )

        if "features" not in meta.keys():
            raise ValueError("features must be in meta")
        if len(meta["features"]) != array.shape[-1]:
            print(meta["features"])
            print(len(meta["features"]), array.shape)
            raise ValueError(
                "features length and array features should be equal"
            )

        if len(array.shape) > 2:
            # Check dates
            if "dates" not in meta.keys():
                raise ValueError("dates must be in meta")

            # Check date mapping
            if len(meta["dates"]) != array.shape[-3] and array.shape[-3] != 1:
                if "date_mapping" not in meta.keys():
                    raise ValueError(
                        f'date_mapping must be in meta [len(dates): {len(meta["dates"])} array.shape: {array.shape[-3]}]'
                    )

                if len(meta["dates"]) != len(meta["date_mapping"]):
                    raise ValueError(
                        f'dates length {len(meta["dates"])} and date_mapping length {len(meta["date_mapping"])} should be equal'
                    )
                if meta["date_mapping"].min() < 0:
                    raise ValueError(
                        f'minimum date_mapping values {meta["date_mapping"].min()} should be greater than zero'
                    )
                if meta["date_mapping"].max() > array.shape[-3]:
                    raise ValueError(
                        f'maximum date_mapping values {meta["date_mapping"].max()} should be less than array shape {array.shape[-3]}'
                    )

            if "original_dates" in meta.keys():
                if len(meta["original_dates"]) != array.shape[0]:
                    print(meta["original_dates"])
                    print(len(meta["original_dates"]), array.shape)
                    raise ValueError(
                        "original_dates and array dates length should be equal"
                    )

    def _modify_array_meta(
        self,
        array: np.ndarray,
        meta: dict,
        features: Sequence[str] | None = None,
    ) -> tuple[dict, np.ndarray]:

        # Adjust array shape
        needed_dims = 2
        if "dates" in meta.keys():
            needed_dims += 1
        if len(array.shape) < needed_dims:
            array = np.expand_dims(array, -1)

        # Check if features are in meta
        if "features" not in meta.keys():
            if features is None:
                raise ValueError("features must be provided if not in meta")
            meta["features"] = np.asarray(features)

        self._check_meta_validity(array=array, meta=meta)

        meta, array = AMData.expand(meta=meta, array=array)

        meta, array = AMData.sort(meta=meta, array=array)

        self._check_meta_validity(array=array, meta=meta)

        return meta, array

    def _subset_array_meta(
        self,
        array: np.ndarray,
        meta: dict,
        samples_slice: slice | None = None,
        dates_slice: slice | None = None,
    ) -> tuple[dict, np.ndarray]:

        if samples_slice is not None:
            array = array[..., samples_slice, :]
            meta["samples"] = meta["samples"][samples_slice]

        if len(array.shape) > 2:
            if dates_slice is not None:
                array = array[dates_slice, ...]
                meta["dates"] = meta["dates"][dates_slice]

        return meta, array

    def _load_AM_file(
        self,
        feature: str,
        meta_file: pl.Path,
        array_file: pl.Path,
        name: str | None = None,
        verbose: int = 1,
    ) -> tuple[dict, np.ndarray]:

        meta = self._load_meta(meta_file=meta_file, name=name)
        array = self._load_array(array_file=array_file, name=name)

        meta, array = self._modify_array_meta(
            array=array, meta=meta, features=[feature]
        )

        if verbose > 0:
            print(f"loaded file {array_file.stem}: {array.shape}")

        return meta, array

    def _load_AM_directory(
        self,
        feature: str,
        directory: pl.Path,
        name: str | None = None,
        recursive: bool = True,
        verbose: int = 1,
    ) -> tuple[dict, np.ndarray]:

        meta_files = self._find_meta_files(
            directory=directory, feature=feature, recursive=recursive
        )
        array_files = self._find_array_files(
            directory=directory, feature=feature, recursive=recursive
        )

        metas = []
        arrays = []
        for meta_file, array_file in zip(meta_files, array_files):
            if name is not None:
                if meta_file.suffix == ".pkl":
                    with open(meta_file.resolve(), "rb") as file:
                        meta = pickle.load(file)
                elif meta_file.suffix == ".json":
                    with open(meta_file.resolve(), "r") as file:
                        meta = json.load(file)
                if name not in meta.keys():
                    continue

            meta, array = self._load_AM_file(
                meta_file=meta_file,
                array_file=array_file,
                feature=feature,
                name=name,
                verbose=verbose - 1,
            )
            metas.append(meta)
            arrays.append(array)

        if len(metas) == 0 or len(arrays) == 0:
            raise FileNotFoundError(
                f"no files found for feature {feature} in {directory}"
            )

        meta, array = AMData.concatenate(
            direction="sample", metas=metas, arrays=arrays
        )
        if len(metas) > 1 or len(arrays) > 1:
            meta, array = AMData.sort(meta=meta, array=array)

        if verbose > 0:
            print(f"loaded directory ({len(meta_files)} files): {array.shape}")

        return meta, array

    def _load_AM_feature(
        self,
        feature: str,
        directories: Sequence[pl.Path],
        name: str | None = None,
        dates_slice: slice | None = None,
        samples_slice: slice | None = None,
        recursive: bool = True,
        verbose: int = 1,
    ) -> tuple[dict, np.ndarray]:

        metas = []
        arrays = []
        for directory in directories:
            meta, array = self._load_AM_directory(
                feature=feature,
                directory=directory,
                name=name,
                recursive=recursive,
                verbose=verbose - 1,
            )
            metas.append(meta)
            arrays.append(array)

        meta, array = AMData.concatenate(
            direction="sample", metas=metas, arrays=arrays
        )
        if len(metas) > 1 or len(arrays) > 1:
            meta, array = AMData.sort(meta=meta, array=array)

        meta, array = self._subset_array_meta(
            array=array,
            meta=meta,
            samples_slice=samples_slice,
            dates_slice=dates_slice,
        )

        if verbose > 0:
            print(
                f"loaded feature ({len(directories)} directories): {array.shape}"
            )

        return meta, array

    def load(
        self,
        directories: Sequence[pl.Path],
        features: Sequence[str],
        name: str | None = None,
        dates_slice: slice | None = None,
        samples_slice: slice | None = None,
        recursive: bool = True,
        verbose: int = 0,
    ) -> AMData:

        metas = []
        arrays = []
        for feature in features:
            meta, array = self._load_AM_feature(
                feature=feature,
                directories=directories,
                name=name,
                dates_slice=dates_slice,
                samples_slice=samples_slice,
                recursive=recursive,
                verbose=verbose - 1,
            )

            metas.append(meta)
            arrays.append(array)

        meta, array = AMData.concatenate(
            direction="feature", metas=metas, arrays=arrays
        )

        self.meta = meta
        self.array = array
        if verbose > 0:
            print(f"loaded {self}")

        return self

    def load_combined(
        self,
        directories: Sequence[pl.Path],
        combined_pattern: str,
        sort_features: Sequence[str],
        name: str | None = None,
        dates_slice: slice | None = None,
        samples_slice: slice | None = None,
        recursive: bool = True,
        verbose: int = 0,
    ) -> AMData:

        combined_features = []
        for directory in directories:
            features = [
                f.stem for f in directory.rglob(f"{combined_pattern}*.npz")
            ]
            combined_features += features
            features = [
                f.stem for f in directory.rglob(f"{combined_pattern}*.npy")
            ]
            combined_features += features
        combined_features = sorted(set(combined_features))

        self.load(
            directories=directories,
            features=combined_features,
            name=name,
            dates_slice=dates_slice,
            samples_slice=samples_slice,
            recursive=recursive,
            verbose=verbose - 1,
        )

        sort_indices = []
        for feature in sort_features:
            index = np.nonzero(self.meta["features"] == feature)[0][0]
            sort_indices.append(index)
        sort_indices = np.array(sort_indices)

        self.meta["features"] = self.meta["features"][sort_indices]
        self.array = self.array[..., sort_indices]

        return self

    def load_meta(
        self,
        directories: Sequence[pl.Path],
        features: Sequence[str],
        name: str | None = None,
        dates_slice: slice | None = None,
        samples_slice: slice | None = None,
        recursive: bool = True,
        verbose: int = 0,
    ) -> AMData:

        fmetas = []
        for feature in features:

            dmetas = []
            for directory in directories:

                meta_files = self._find_meta_files(
                    directory=directory,
                    feature=feature,
                    recursive=recursive,
                )

                metas = []
                for meta_file in meta_files:

                    if name is not None:
                        if meta_file.suffix == ".pkl":
                            with open(meta_file.resolve(), "rb") as file:
                                meta = pickle.load(file)
                        elif meta_file.suffix == ".json":
                            with open(meta_file.resolve(), "r") as file:
                                meta = json.load(file)
                        if name not in meta.keys():
                            continue

                    # Load
                    meta = self._load_meta(
                        meta_file=meta_file,
                        name=name,
                    )

                    # Check if features are in meta
                    if "features" not in meta.keys():
                        if features is None:
                            raise ValueError(
                                "features must be provided if not in meta"
                            )
                        meta["features"] = np.asarray(features)

                    if "original_lons" in meta.keys():
                        meta.pop("original_lons")
                    if "original_lats" in meta.keys():
                        meta.pop("original_lats")
                    if "spatial_mapping" in meta.keys():
                        meta.pop("spatial_mapping")
                    if "original_dates" in meta.keys():
                        meta.pop("original_dates")
                    if "date_mapping" in meta.keys():
                        meta.pop("date_mapping")

                    if verbose > 0:
                        print(f"loaded file {meta_file.stem}")

                    # Append
                    metas.append(meta)

                if len(metas) == 0:
                    raise FileNotFoundError(
                        f"no meta files found for feature {feature} in {directory}"
                    )

                # Concatenate samples
                meta = metas[0].copy()
                meta["samples"] = np.concatenate(
                    [meta["samples"] for meta in metas]
                )

                # Sort
                sort_indices = np.argsort(meta["samples"])
                meta["samples"] = meta["samples"][sort_indices]

                # Append
                dmetas.append(meta)

            # Concatenate samples
            meta = dmetas[0].copy()
            meta["samples"] = np.concatenate(
                [meta["samples"] for meta in dmetas]
            )

            # Sort
            sort_indices = np.argsort(meta["samples"])
            meta["samples"] = meta["samples"][sort_indices]

            # Slice
            if samples_slice is not None:
                meta["samples"] = meta["samples"][samples_slice]
            if dates_slice is not None:
                meta["dates"] = meta["dates"][dates_slice]

            # Append
            fmetas.append(meta)

        # Concatenate features
        meta = fmetas[0].copy()
        meta["features"] = np.concatenate(
            [meta["features"] for meta in fmetas]
        )

        self.meta = meta
        if verbose > 0:
            print(f"loaded meta {self}")

        return self

    def _save_meta(
        self,
        meta_out: pl.Path,
        meta: dict,
        name: str | None = None,
    ):

        # Convert all arrays to lists
        for key, value in meta.items():
            if not isinstance(value, np.ndarray):
                continue
            meta[key] = value.tolist()

        if name is not None:
            dates = meta.pop("dates", None)
            original_dates = meta.pop("original_dates", None)
            date_mapping = meta.pop("date_mapping", None)
            meta = {name: meta}
            if dates is not None:
                meta["dates"] = dates
            if original_dates is not None:
                meta["original_dates"] = original_dates
            if date_mapping is not None:
                meta["date_mapping"] = date_mapping

            if meta_out.exists():
                if meta_out.suffix == ".pkl":
                    with open(meta_out.resolve(), "rb") as file:
                        existing = pickle.load(file)
                elif meta_out.suffix == ".json":
                    with open(meta_out.resolve(), "r") as file:
                        existing = json.load(file)
                else:
                    raise ValueError(
                        f"File type {meta_out.suffix} not supported"
                    )
                if name not in existing.keys():
                    existing[name] = meta[name]
                else:
                    warnings.warn(
                        f"key {name} already exists in {meta_out}, skipping",
                        category=UserWarning,
                    )
                meta = existing
                meta_out.unlink()

        meta_tmp = meta_out.with_suffix(f".tmp{meta_out.suffix}")
        meta_out.parent.mkdir(parents=True, exist_ok=True)
        if meta_out.suffix == ".pkl":
            with open(meta_tmp.resolve(), "wb") as file:
                pickle.dump(meta, file)
        elif meta_out.suffix == ".json":
            with open(meta_tmp.resolve(), "w") as file:
                json.dump(meta, file, default=str, indent=4)
        else:
            raise ValueError(f"File type {meta_out.suffix} not supported")
        sh.move(meta_tmp, meta_out)

    def _save_array(
        self,
        array_out: pl.Path,
        array: np.ndarray,
        name: str | None = None,
    ):
        array_tmp = array_out.with_suffix(f".tmp{array_out.suffix}")
        array_out.parent.mkdir(parents=True, exist_ok=True)
        if array_out.suffix == ".npy":
            if name is not None:
                raise ValueError("name cannot be used with .npy files")
            np.save(array_tmp, array)
            sh.move(array_tmp, array_out)
        elif array_out.suffix == ".npz":
            if name is None:
                raise ValueError("name must be provided for .npz files")
            if not array_out.exists():
                np.savez_compressed(array_tmp, **{name: array})
                sh.move(array_tmp, array_out)
            else:
                bio = io.BytesIO()
                np.save(bio, array)
                with zipfile.ZipFile(array_out, "a") as zipf:
                    zipname = f"{name}.npy"
                    if zipname not in zipf.namelist():
                        # careful, the file below must be .npy
                        zipf.writestr(zipname, data=bio.getbuffer().tobytes())
                    else:
                        warnings.warn(
                            f"file {zipname} already exists in {array_out}, skipping",
                            category=UserWarning,
                        )
        else:
            raise ValueError(f"File type {array_out.suffix} not supported")

    def _save_AM_feature(
        self,
        feature_index: int,
        feature: str,
        directory: pl.Path,
        json: bool = True,
        name: str | None = None,
        verbose: int = 1,
    ):

        feature_meta = self.meta.copy()
        feature_meta["features"] = [feature]
        feature_array = self.array[..., feature_index]

        if json:
            meta_out = directory / f"{feature}_meta.json"
        else:
            meta_out = directory / f"{feature}_meta.pkl"
        self._save_meta(
            meta_out=meta_out,
            meta=feature_meta,
            name=name,
        )

        if name is None:
            array_out = directory / f"{feature}.npy"
        else:
            array_out = directory / f"{feature}.npz"
        self._save_array(
            array_out=array_out,
            array=feature_array,
            name=name,
        )

        if verbose > 0:
            print(f"saved feature: {feature_array.shape}")

    def save(
        self,
        directory: pl.Path,
        json: bool = True,
        name: str | None = None,
        verbose: int = 0,
    ):

        self._check_meta_validity(array=self.array, meta=self.meta)

        for feature_index, feature in enumerate(self.meta["features"]):
            self._save_AM_feature(
                feature_index=feature_index,
                feature=feature,
                directory=directory,
                json=json,
                name=name,
                verbose=verbose - 1,
            )

        if verbose > 0:
            print(f"saved {self}")

    def save_combined(
        self,
        feature: str,
        directory: pl.Path,
        json: bool = True,
        name: str | None = None,
        verbose: int = 0,
    ):

        self._check_meta_validity(array=self.array, meta=self.meta)

        if json:
            meta_out = directory / f"{feature}_meta.json"
        else:
            meta_out = directory / f"{feature}_meta.pkl"
        self._save_meta(
            meta_out=meta_out,
            meta=self.meta,
            name=name,
        )

        if name is None:
            array_out = directory / f"{feature}.npy"
        else:
            array_out = directory / f"{feature}.npz"
        self._save_array(
            array_out=array_out,
            array=self.array,
            name=name,
        )

        if verbose > 0:
            print(f"saved full: {self.array.shape}")

    def has_dates(self) -> bool:
        if self.array is None:
            raise ValueError("data has not been set")
        return len(self.array.shape) > 2

    def __repr__(self):
        string = f"{type(self).__name__}"
        if self.meta is not None:
            string += f" with meta [{len(self.meta.keys())} keys]"
        else:
            string += " without meta [None]"
        string += " and"
        if self.array is not None:
            string += f" array [{tuple(self.array.shape)} shape]"
        else:
            string += " without array [None]"
        return string

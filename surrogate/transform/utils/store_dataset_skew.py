import pathlib as pl
import warnings

import pandas as pd
import numpy as np
import scipy.stats as stats

from utils.data.AMData import AMData


def store_dataset_skew(
    setup_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    subset: str = "train",
    transformer_types: list = ["default", "log10-sqrt"],
    verbose: int = 1,
):

    setup_subset_dirs = setup_dir.rglob(f"{subset}/")
    setup_subset_dirs = sorted(setup_subset_dirs)

    # setup_subset_dir = setup_subset_dirs[0]
    for setup_subset_dir in setup_subset_dirs:
        subset_dir = setup_subset_dir.relative_to(setup_dir)
        if verbose > 0:
            print(f"subset_dir: {subset_dir}")

        setup_dataset_dirs = setup_subset_dir.rglob(f"{dataset}/")
        setup_dataset_dirs = sorted(setup_dataset_dirs)

        # setup_dataset_dir = setup_dataset_dirs[0]
        for setup_dataset_dir in setup_dataset_dirs:
            dataset_dir = setup_dataset_dir.relative_to(setup_subset_dir)
            if verbose > 0:
                print(f"dataset_dir: {dataset_dir}")

            out_dataset_dir = out_dir / subset_dir.parent / dataset_dir

            features = [f.stem for f in setup_dataset_dir.rglob("*.npy")]
            features = sorted(set(features))

            # feature = features[0]
            for feature in features:
                if verbose > 0:
                    print(f"feature: {feature}")

                skew_out = out_dataset_dir / f"{feature}_skew.csv"
                if skew_out.exists():
                    print(f"skew_out exists: {skew_out}")
                    continue

                data = AMData().load(
                    directories=[setup_dataset_dir],
                    features=[feature],
                    verbose=verbose - 1,
                )
                array = data.array.flatten()

                array = np.sort(array)
                array = array - array[0]

                skews = []
                transformers = []

                # transformer_type = transformer_types[0]
                for transformer_type in transformer_types:
                    if transformer_type == "default":
                        array_transformed = array
                    elif transformer_type == "log10-sqrt":
                        array_transformed = np.log10(np.sqrt(array) + 1)
                    else:
                        raise ValueError(
                            "Unkown type {}".format(transformer_type)
                        )

                    with warnings.catch_warnings():
                        warnings.simplefilter(
                            "ignore", category=RuntimeWarning
                        )
                        skew = np.abs(stats.skew(a=array_transformed))

                    skews.append(skew)
                    transformers.append(transformer_type)

                skew_df = {"skew": skews, "transformer": transformers}
                skew_df = pd.DataFrame(skew_df)

                skew_out.parent.mkdir(parents=True, exist_ok=True)
                skew_df.to_csv(skew_out, index=False)

import pathlib as pl
import pickle

import pandas as pd

from utils.data.AMData import AMData
from nn.functional.SuperStandardTransformer import SuperStandardTransformer


def store_dataset_transformers(
    setup_dir: pl.Path,
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    subset: str = "train",
    transformer_types: list[str] = [
        "standard",
        "sqrt_standard",
        "log_standard",
    ],
    limits: dict[str, tuple[float, float]] | None = None,
    force_output: bool = False,
    verbose: int = 1,
):

    skew_files = save_dir.rglob(f"{dataset}_skew.csv")
    skew_files = sorted(skew_files)

    for skew_file in skew_files:
        sub_dir = skew_file.parent.relative_to(save_dir)
        if verbose > 0:
            print(f"sub_dir: {sub_dir}")

        setup_subset_dir = setup_dir / subset
        setup_sub_dir = setup_subset_dir / sub_dir
        setup_dataset_dir = setup_sub_dir / dataset

        out_sub_dir = out_dir / sub_dir
        out_dataset_dir = out_sub_dir / dataset

        skew = pd.read_csv(skew_file)

        features = skew["feature"]
        features = sorted(features)

        # feature = features[0]
        for feature in features:
            if verbose > 0:
                print(f"feature: {feature}")

            minimum = False
            maximum = False
            if limits is not None:
                minimum, maximum = limits[feature]

            data = AMData().load(
                directories=[setup_dataset_dir], features=[feature]
            )
            array = data.array.flatten()

            # transformer_type = transformer_types[0]
            for transformer_type in transformer_types:
                if verbose > 0:
                    print(f"transformer_type: {transformer_type}")

                out_transformer_dir = out_dataset_dir / transformer_type

                transform_out = (
                    out_transformer_dir / f"{feature}_transformer.pkl"
                )
                if transform_out.exists() and not force_output:
                    print(f"transform_out exists: {transform_out}")
                    continue

                transformer = SuperStandardTransformer(
                    minimum=minimum,
                    maximum=maximum,
                )

                exponent = 1.0
                log = False
                base = None
                if "sqrt_" in transformer_type:
                    exponent = 1 / 2
                elif "sq_" in transformer_type:
                    exponent = 2
                elif "curt_" in transformer_type:
                    exponent = 1 / 3
                elif "cu_" in transformer_type:
                    exponent = 3

                if "log" in transformer_type:
                    log = True
                    if "log10" in transformer_type:
                        base = 10
                    elif "log2" in transformer_type:
                        base = 2

                do_adjust = skew.loc[
                    skew["feature"] == feature, "improvement"
                ].values[0]
                if do_adjust:
                    transformer = SuperStandardTransformer(
                        exponent=exponent,
                        log=log,
                        base=base,
                        minimum=minimum,
                        maximum=maximum,
                    )
                transformer.fit(data=array)

                transform_out.parent.mkdir(parents=True, exist_ok=True)
                with open(transform_out, "wb") as file:
                    pickle.dump(transformer, file)

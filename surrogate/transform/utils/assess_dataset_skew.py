import pathlib as pl

import pandas as pd


def assess_dataset_skew(
    save_dir: pl.Path, out_dir: pl.Path, dataset: str, verbose: int = 1
):

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        if verbose > 0:
            print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir.parent
        skew_out = out_dataset_dir / f"{dataset}_skew.csv"

        skews = []

        skew_files = save_dataset_dir.glob("*_skew.csv")
        skew_files = sorted(skew_files)

        for skew_file in skew_files:
            feature = skew_file.stem.replace("_skew", "")
            name = feature
            name = name.replace("forest_", "")
            name = name.replace("grassland_", "")
            name = name.replace("irrNonPaddy_", "")
            name = name.replace("irrPaddy_", "")
            name = name.replace("upstream_", "")
            skew = pd.read_csv(skew_file)
            skew["feature"] = feature
            skew["name"] = name
            skews.append(skew)
        skew = pd.concat(skews)

        skew = pd.pivot(
            skew,
            columns=["transformer"],
            values=["skew"],
            index=["feature", "name"],
        )
        skew.columns = [
            "_".join(str(s).strip() for s in col if s) for col in skew.columns
        ]
        skew = skew.reset_index()

        skew["skew_improvement"] = (
            skew["skew_default"] - skew["skew_log10-sqrt"]
        )
        skew["skew_rimprovement"] = (
            skew["skew_improvement"] / skew["skew_default"]
        )

        skew["improvement_orig"] = (skew["skew_improvement"] > 0.25) & (
            skew["skew_rimprovement"] > 0.25
        )
        skew["improvement_orig"] = skew["improvement_orig"] & (
            skew["skew_default"] > 1.5
        )

        if dataset == "input":
            # Set all variables available in landcovers to the forest and grassland average
            skew_agg = skew.loc[
                skew["feature"].str.contains("forest_")
                | skew["feature"].str.contains("grassland_")
            ].copy()
            skew_agg = (
                skew_agg.groupby("name")
                .agg({"improvement_orig": "mean"})
                .reset_index()
            )
            skew_agg["improvement"] = skew_agg["improvement_orig"] > 0.5
            skew_agg = skew_agg.drop(columns=["improvement_orig"])
            skew = skew.merge(skew_agg, how="outer", on="name")
            skew.loc[pd.isna(skew["improvement"]), "improvement"] = skew.loc[
                pd.isna(skew["improvement"]), "improvement_orig"
            ]
        else:
            skew["improvement"] = skew["improvement_orig"]

        skew_out.parent.mkdir(parents=True, exist_ok=True)
        skew.to_csv(skew_out)

import pathlib as pl
import pandas as pd


save_dirs = [
    pl.Path("exp2c_equifinality/saves"),
]
predict_dir = pl.Path("../../evaluate/predict")
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"

save_dir = save_dirs[0]
for save_dir in save_dirs:
    print(f"save_dir: {save_dir}")

    parts = save_dir.parts
    experiment = parts[0]

    out_experiment_dir = out_dir / experiment
    variability_out = out_experiment_dir / "variability.csv"
    # if variability_out.exists():
    #     print(f"Skipping existing experiment: {experiment}")
    #     continue

    predict_save_dir = predict_dir / save_dir
    predict_subset_dir = predict_save_dir / subset
    predict_dataset_dirs = predict_subset_dir.rglob(f"{dataset}/")
    predict_dataset_dirs = sorted(predict_dataset_dirs)

    dataset_values = {}
    predict_dataset_dir = predict_dataset_dirs[0]
    for predict_dataset_dir in predict_dataset_dirs:
        dataset_dir = predict_dataset_dir.relative_to(predict_dir)
        print(f"dataset_dir: {dataset_dir}")

        parts = dataset_dir.parts
        repeat = parts[-2]
        function = parts[-4]

        features = [
            f.name.replace("_hi.csv", "")
            for f in predict_dataset_dir.rglob("*_hi.csv")
        ]
        features = sorted(features)

        feature_values = {}
        feature = features[0]
        for feature in features:

            predict_file = predict_dataset_dir / f"{feature}_hi.csv"
            values = pd.read_csv(predict_file, index_col="sample")
            feature_values[feature] = values
        values = pd.concat(
            feature_values,
            axis=0,
            names=["feature", "sample"],
        )
        dataset_values[(function, repeat)] = values
    values = pd.concat(
        dataset_values,
        axis=0,
        names=["function", "repeat", "feature", "sample"],
    )

    variability = values.copy()
    variability = variability.groupby(["function", "feature", "sample"])
    variability = variability.agg({"value": ["mean", "std"]})
    variability.columns = ["mean", "std"]
    variability["variability"] = variability["std"] / variability["mean"] * 100

    variability = variability.drop(columns=["mean", "std"])

    variability_out.parent.mkdir(parents=True, exist_ok=True)
    variability.to_csv(variability_out, index=True)

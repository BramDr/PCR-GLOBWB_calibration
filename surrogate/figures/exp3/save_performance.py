import pathlib as pl
import pandas as pd

save_dirs = {
    "exp3a": pl.Path("../../evaluate/predict/exp3a/saves"),
    "exp3b": pl.Path("../../evaluate/predict/exp3b/saves"),
    # "exp3c": pl.Path("../../evaluate/predict/exp3c/saves"),
}
setup_dir = pl.Path("../../evaluate/setup/worldwide/transfer/saves")
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"

performances = []
experiment, save_dir = next(iter(save_dirs.items()))
for experiment, save_dir in save_dirs.items():
    print(f"experiment: {experiment}")

    save_subset_dir = save_dir / subset
    save_dataset_dirs = save_subset_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    experiment_performances = []
    save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        parts = dataset_dir.parts
        function = parts[2]

        setup_dataset_dir = setup_dir / "/".join(parts[:3]) / parts[-1]

        features = [
            f.name.replace("_hi.csv", "")
            for f in save_dataset_dir.rglob("*_hi.csv")
        ]
        features = sorted(features)

        feature_performances = []
        feature = features[0]
        for feature in features:

            performance_file = save_dataset_dir / f"{feature}_hi.csv"
            save_performance = pd.read_csv(performance_file)

            performance_file = setup_dataset_dir / f"{feature}_hi.csv"
            setup_performance = pd.read_csv(performance_file)

            performance = pd.merge(
                save_performance,
                setup_performance,
                how="inner",
                on="sample",
                suffixes=("_save", "_setup"),
            )

            performance["feature"] = feature
            feature_performances.append(performance)
        performance = pd.concat(feature_performances)
        performance["function"] = function
        experiment_performances.append(performance)
    performance = pd.concat(experiment_performances)
    performance["experiment"] = experiment
    performances.append(performance)
performance = pd.concat(performances)

performance["error"] = performance["value_save"] - performance["value_setup"]

reference = performance.groupby(["experiment", "function", "feature"])
reference = reference.agg({"value_setup": "mean"})
reference = reference.rename(columns={"value_setup": "reference"})

reference2 = performance.groupby(["experiment", "function", "feature"])
reference2 = reference2.agg({"value_setup": ["min", "max"]})
reference2.columns = ["min", "max"]
reference2["reference"] = reference2["max"] - reference2["min"]
reference2 = reference2.drop(columns=["min", "max"])

performance = performance.merge(
    reference2,
    how="inner",
    on=["experiment", "function", "feature"],
)
performance["error"] = performance["error"] / performance["reference"]
performance["error"] = performance["error"] * 100
performance["error"] = performance["error"].abs()

performance = performance.drop(
    columns=["sample", "value_save", "value_setup", "reference"]
)

performance_out = out_dir / "performance.csv"
performance_out.parent.mkdir(parents=True, exist_ok=True)
performance.to_csv(performance_out, index=False)

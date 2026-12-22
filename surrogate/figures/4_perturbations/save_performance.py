import pathlib as pl
import pandas as pd

save_dirs = [pl.Path("exp3a_perturbed/saves")]
# Unperturbed end points of the perturbation axis, added for the functions
# present in the perturbed experiment: factor 0 trains on the surrogate's own
# predictions (exp2a), factor 1 on the PCR-GLOBWB output (exp3a)
end_point_dirs = {
    "0.00": pl.Path("exp2a/saves"),
    "1.00": pl.Path("exp3a/saves"),
}
setup_dir = pl.Path("../../evaluate/setup/worldwide/transfer/saves")
predict_dir = pl.Path("../../evaluate/predict")
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"


def load_values(
    predict_dataset_dir: pl.Path,
    setup_dataset_dir: pl.Path,
) -> pd.DataFrame:
    features = [
        f.name.replace("_hi.csv", "")
        for f in predict_dataset_dir.rglob("*_hi.csv")
    ]
    features = sorted(features)
    assert len(features) > 0, f"no features in {predict_dataset_dir}"

    feature_values = {}
    feature = features[0]
    for feature in features:

        predict_file = predict_dataset_dir / f"{feature}_hi.csv"
        predict_values = pd.read_csv(predict_file, index_col="sample")

        setup_file = setup_dataset_dir / f"{feature}_hi.csv"
        setup_values = pd.read_csv(setup_file, index_col="sample")

        values = pd.merge(
            predict_values,
            setup_values,
            how="outer",
            left_index=True,
            right_index=True,
            suffixes=("_save", "_setup"),
        )
        assert not values.isna().any().any()

        feature_values[feature] = values
    values = pd.concat(
        feature_values,
        axis=0,
        names=["feature", "sample"],
    )
    return values


save_dir = save_dirs[0]
for save_dir in save_dirs:
    print(f"save_dir: {save_dir}")

    parts = save_dir.parts
    experiment = parts[0]

    out_experiment_dir = out_dir / experiment
    performance_out = out_experiment_dir / "performance.csv"
    # if performance_out.exists():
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
        perturbation = parts[-2]
        function = parts[-4]

        setup_dataset_dir = setup_dir / "/".join(parts[2:-3]) / parts[-1]

        values = load_values(
            predict_dataset_dir=predict_dataset_dir,
            setup_dataset_dir=setup_dataset_dir,
        )
        dataset_values[(function, perturbation)] = values

    functions = sorted(set(function for function, _ in dataset_values))
    for perturbation, end_point_dir in end_point_dirs.items():
        for function in functions:
            function_dir = pl.Path(subset) / "functions" / function / dataset
            predict_dataset_dir = predict_dir / end_point_dir / function_dir
            print(f"dataset_dir: {predict_dataset_dir.relative_to(predict_dir)}")

            setup_dataset_dir = setup_dir / function_dir

            values = load_values(
                predict_dataset_dir=predict_dataset_dir,
                setup_dataset_dir=setup_dataset_dir,
            )
            dataset_values[(function, perturbation)] = values

    values = pd.concat(
        dataset_values,
        axis=0,
        names=["function", "perturbation", "feature", "sample"],
    )

    performance = values.copy()
    performance["error"] = (
        performance["value_save"] - performance["value_setup"]
    )

    reference = performance.groupby(["function", "feature"])
    reference = reference.agg({"value_setup": ["min", "max"]})
    reference.columns = ["min", "max"]
    reference["reference"] = reference["max"] - reference["min"]
    reference = reference.drop(columns=["min", "max"])

    performance = performance.merge(
        reference,
        how="left",
        left_index=True,
        right_index=True,
    )
    assert not performance.isna().any().any()

    performance["error"] = performance["error"] / performance["reference"]
    performance["error"] = performance["error"] * 100
    performance["error"] = performance["error"].abs()

    performance = performance.drop(
        columns=["value_save", "value_setup", "reference"]
    )

    performance_out.parent.mkdir(parents=True, exist_ok=True)
    performance.to_csv(performance_out, index=True)

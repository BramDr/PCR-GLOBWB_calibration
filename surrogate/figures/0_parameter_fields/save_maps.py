import pathlib as pl
import pandas as pd

from figures.utils.mapping import parameter_names

save_dirs = [
    pl.Path("exp1a/saves_world"),
    pl.Path("exp2a/saves_world"),
    pl.Path("exp3a/saves_world"),
]
setup_dir = pl.Path("../../evaluate/setup/transfer/saves_world")
predict_dir = pl.Path("../../evaluate/predict")
dir_out = pl.Path("saves")
function = "lin_ilin"
dataset = "output"

setup_function_dir = setup_dir / "functions" / function
setup_dataset_dir = setup_function_dir / dataset

for feature in parameter_names.keys():
    print(f"feature: {feature}")

    out_feature_dir = dir_out / feature
    maps_out = out_feature_dir / f"maps.csv"
    if maps_out.exists():
        print(f"Skipping existing feature: {feature}")
        continue

    experiment_values = {}

    setup_file = setup_dataset_dir / f"{feature}_sp.csv"
    values = pd.read_csv(setup_file, index_col=["lat", "lon"])
    experiment_values["synthetic"] = values

    save_dir = save_dirs[0]
    for save_dir in save_dirs:
        parts = save_dir.parts
        experiment = parts[0]

        predict_save_dir = predict_dir / save_dir
        predict_function_dir = predict_save_dir / "functions" / function
        predict_dataset_dir = predict_function_dir / dataset

        predict_file = predict_dataset_dir / f"{feature}_sp.csv"
        values = pd.read_csv(predict_file, index_col=["lat", "lon"])

        experiment_values[experiment] = values
    values = pd.concat(
        experiment_values,
        axis=0,
        names=["experiment", "lat", "lon"],
    )

    maps = values.copy()

    reference = maps.loc[("synthetic", slice(None), slice(None))]
    reference = reference.agg({"mean": ["min", "max"]})
    reference_min = reference.loc["min", "mean"]
    reference_max = reference.loc["max", "mean"]

    maps["value"] = (maps["mean"] - reference_min) / (
        reference_max - reference_min
    )

    maps = maps.drop(columns=["mean"])

    maps_out.parent.mkdir(parents=True, exist_ok=True)
    maps.to_csv(maps_out, index=True)

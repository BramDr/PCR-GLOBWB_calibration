import pathlib as pl
import pandas as pd

feature_files = [pl.Path("features_input.csv"), pl.Path("features_output.csv")]

feature_file = feature_files[0]
for feature_file in feature_files:
    print(f"feature_file: {feature_file}")

    features = pd.read_csv(feature_file).fillna("")

    features["feature"] = features["name"]

    orig_columns = features.columns
    if "sector" in orig_columns:
        features["feature"] = [
            f"{sector}_{feature}" if sector != "" else feature
            for feature, sector in zip(features["feature"], features["sector"])
        ]

    if "postfix" in orig_columns:
        features["feature"] = [
            f"{feature}-{postfix}" if postfix != "" else feature
            for feature, postfix in zip(
                features["feature"], features["postfix"]
            )
        ]

    if "spatial" in orig_columns:
        features["feature"] = [
            f"{feature}_spat-{spatial}" if spatial != "" else feature
            for feature, spatial in zip(
                features["feature"], features["spatial"]
            )
        ]

    if "temporal" in orig_columns:
        features["feature"] = [
            f"{feature}_temp-{temporal}" if temporal != "" else feature
            for feature, temporal in zip(
                features["feature"], features["temporal"]
            )
        ]

    features = features[orig_columns]

    features.to_csv(feature_file, index=False)

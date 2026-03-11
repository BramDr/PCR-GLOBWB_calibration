import pathlib as pl
import pandas as pd

feature_files = [pl.Path("features_input.csv"), pl.Path("features_output.csv")]

feature_file = feature_files[1]
for feature_file in feature_files:
    print(f"feature_file: {feature_file}")

    features = pd.read_csv(feature_file, na_filter=False)
    orig_features = features.copy()

    if "aggregation" not in features.columns:
        features["aggregation"] = ""
    if "section" not in features.columns:
        features["section"] = ""
    if "conversion" not in features.columns:
        features["conversion"] = ""

    features["section_name"] = [
        s.split("Options")[0] for s in features["section"]
    ]
    features["aggregation_name"] = [
        "agg" if a != "" else "" for a in features["aggregation"]
    ]
    features["aggregation_name"] = [
        "flux" if c == "to_flux" else a
        for a, c in zip(features["aggregation_name"], features["conversion"])
    ]
    features["aggregation_name"] = [
        "mean" if c == "to_mean" else a
        for a, c in zip(features["aggregation_name"], features["conversion"])
    ]
    features["aggregation_name"] = [
        "anomaly" if c == "to_anomaly" else a
        for a, c in zip(features["aggregation_name"], features["conversion"])
    ]

    name_fields = [
        list(filter(lambda f: f != "", [s, n, a]))
        for s, n, a in zip(
            features["section_name"],
            features["name"],
            features["aggregation_name"],
        )
    ]
    features["feature"] = ["_".join(f) for f in name_fields]

    features = features[orig_features.columns.tolist()]
    features.to_csv(feature_file, index=False)

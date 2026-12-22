import pathlib as pl

import numpy as np
import pandas as pd

behaviour_dir = pl.Path("../../behaviour/saves")
out_dir = pl.Path("saves")

outputs = [
    ("mean", "evapotranspiration"),
    ("mean", "snow_water_equivalent_active"),
    ("std", "total_water_thickness_anomaly"),
    ("std", "upper_storage_anomaly"),
]
sign_thresholds = {
    ("mean", "snow_water_equivalent_active"): 0.01,
}

pairs_file = behaviour_dir / "pairs.csv"
pairs = pd.read_csv(pairs_file)

diffs_file = behaviour_dir / "diffs.parquet"
diffs = pd.read_parquet(diffs_file)
diffs = diffs["difference"].unstack("mode")


def thresholded_sign(values: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(np.abs(values) < threshold, 0.0, np.sign(values))


metrics = []
for agg, feature in outputs:
    feature_diffs = diffs.loc[(agg, feature)]
    sign_threshold = sign_thresholds.get((agg, feature), np.nan)

    for parameter, parameter_pairs in pairs.groupby("parameter"):
        print(f"agg: {agg}, feature: {feature}, parameter: {parameter}")

        parameter_diffs = feature_diffs.loc[parameter_pairs.index]
        fd_setup = parameter_diffs["setup"].values
        fd_predict = parameter_diffs["predict"].values
        assert np.isfinite(fd_setup).all() and np.isfinite(fd_predict).all()

        if np.isnan(sign_threshold):
            sign_setup = np.sign(fd_setup)
            sign_predict = np.sign(fd_predict)
        else:
            param_delta = parameter_pairs["param_delta"].values
            sign_setup = thresholded_sign(fd_setup * param_delta, sign_threshold)
            sign_predict = thresholded_sign(
                fd_predict * param_delta, sign_threshold
            )

        metrics.append(
            {
                "agg": agg,
                "feature": feature,
                "parameter": parameter,
                "pearson_r": np.corrcoef(fd_setup, fd_predict)[0, 1],
                "sign_agreement": np.mean(sign_setup == sign_predict),
                "sign_threshold": sign_threshold,
                "n_pairs": len(parameter_pairs),
            }
        )
metrics = pd.DataFrame(metrics)

metrics_out = out_dir / "metrics_parameter.csv"
metrics_out.parent.mkdir(parents=True, exist_ok=True)
metrics.to_csv(metrics_out, index=False)
print(f"saved: {metrics_out}")

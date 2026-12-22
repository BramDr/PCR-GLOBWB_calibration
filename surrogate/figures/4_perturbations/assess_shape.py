import pathlib as pl

import numpy as np
import pandas as pd


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


def linear_r2(errors: pd.Series) -> float:
    f = errors.index.get_level_values("perturbation").values
    error = errors.values

    slope, intercept = np.polyfit(f, error, deg=1)
    residuals = error - (intercept + slope * f)
    return 1 - np.sum(residuals**2) / np.sum((error - error.mean()) ** 2)


save_dir = pl.Path("saves")

performance_files = save_dir.rglob("performance.csv")
performance_files = sorted(performance_files)

performances = {}
for performance_file in performance_files:
    performance_relative = performance_file.relative_to(save_dir)
    parts = performance_relative.parts
    experiment = parts[0]
    experiment = experiment.replace("_perturbed", "")
    performance = pd.read_csv(
        performance_file,
        index_col=["function", "perturbation", "feature", "sample"],
    )
    performances[experiment] = performance
performance = pd.concat(
    performances,
    axis=0,
    names=["experiment", "function", "perturbation", "feature", "sample"],
)

medians = performance.groupby(["experiment", "perturbation"])["error"].median()
r2 = medians.groupby("experiment").apply(linear_r2)
print("R2 of the median error:")
print(r2)

medians = performance.groupby(
    ["experiment", "function", "feature", "perturbation"]
)["error"].median()
r2_features = medians.groupby(["experiment", "function", "feature"]).apply(
    linear_r2
)
print("\nR2 per function and feature:")
print(r2_features)
print("\nR2 over function-feature combinations:")
print(r2_features.groupby("experiment").agg(["median", q25, q75]))

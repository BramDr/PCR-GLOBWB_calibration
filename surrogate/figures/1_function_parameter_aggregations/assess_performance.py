import pathlib as pl
import pandas as pd


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


save_dir = pl.Path("saves")

performance_files = save_dir.rglob("performance.csv")
performance_files = sorted(performance_files)

performances = {}
for performance_file in performance_files:
    performance_relative = performance_file.relative_to(save_dir)
    parts = performance_relative.parts
    experiment = parts[0]
    performance = pd.read_csv(
        performance_file,
        index_col=["function", "feature", "sample"],
    )
    performances[experiment] = performance
performance = pd.concat(
    performances,
    axis=0,
    names=["experiment", "function", "feature", "sample"],
)

performance_agg = performance.groupby(["experiment"])
performance_agg = performance_agg.agg({"error": ["median", q25, q75]})
print(performance_agg)


performance_agg = performance.groupby(["experiment", "function"])
performance_agg = performance_agg.agg({"error": "median"})
performance_agg = performance_agg.sort_values(
    by=["experiment", "error"], ascending=True
)
print(
    performance_agg.loc[
        performance_agg.index.get_level_values("experiment").str.contains(
            "exp1"
        )
    ]
)


performance_agg = performance.groupby(["experiment", "feature"])
performance_agg = performance_agg.agg({"error": "median"})
performance_agg = performance_agg.sort_values(
    by=["experiment", "error"], ascending=True
)
print(
    performance_agg.loc[
        performance_agg.index.get_level_values("experiment").str.contains(
            "exp2"
        )
    ]
)

performance_agg = performance.groupby(["experiment", "function", "feature"])
performance_agg = performance_agg.agg({"error": ["median", q25, q75]})
performance_agg.columns = ["median", "q25", "q75"]
# aggregate by experiment, selecting the row with the worst q75 error
performance_agg = performance_agg.reset_index()
worst_idx = performance_agg.groupby("experiment")["q75"].idxmax()
print(performance_agg.loc[worst_idx])

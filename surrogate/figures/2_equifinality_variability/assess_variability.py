import pathlib as pl
import pandas as pd


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


save_dir = pl.Path("saves")

variability = pd.read_parquet(save_dir / "variability.parquet")
variability = variability.sort_index()

exp = variability.index.get_level_values("experiment")[0]
fun = variability.index.get_level_values("function")[0]
feat = variability.index.get_level_values("feature")[0]
subset = variability.loc[(exp, fun, feat), :]
nrows = len(subset)
for exp in variability.index.get_level_values("experiment").unique():
    for fun in variability.index.get_level_values("function").unique():
        for feat in variability.index.get_level_values("feature").unique():
            subset = variability.loc[(exp, fun, feat), :]
            assert len(subset) == nrows

for column in ["variability", "difference"]:
    print(f"\n{column}")
    variability_agg = variability.groupby(["experiment", "feature"])
    variability_agg = variability_agg.agg({column: ["median", q25, q75]})
    variability_agg = variability_agg.sort_values(
        by=["experiment", (column, "median")], ascending=True
    )
    print(variability_agg)

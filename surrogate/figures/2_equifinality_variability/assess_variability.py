import pathlib as pl
import pandas as pd


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


save_dir = pl.Path("saves")

variability_files = save_dir.rglob("variability.csv")
variability_files = sorted(variability_files)

variabilitys = {}
for variability_file in variability_files:
    variability_relative = variability_file.relative_to(save_dir)
    parts = variability_relative.parts
    experiment = parts[0]
    experiment = experiment.replace("_equifinality", "")
    variability = pd.read_csv(
        variability_file,
        index_col=["function", "feature", "sample"],
    )
    variabilitys[experiment] = variability
variability = pd.concat(
    variabilitys,
    axis=0,
    names=["experiment", "function", "feature", "sample"],
)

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

variability_agg = variability.groupby(["experiment", "feature"])
variability_agg = variability_agg.agg({"variability": "median"})
variability_agg = variability_agg.sort_values(
    by=["experiment", "variability"], ascending=True
)
print(
    variability_agg.loc[
        variability_agg.index.get_level_values("experiment").str.contains(
            "exp2c"
        )
    ]
)

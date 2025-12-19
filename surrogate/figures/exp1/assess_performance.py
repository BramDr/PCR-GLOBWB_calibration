import pathlib as pl
import pandas as pd
import plotnine as pn

from figures.utils.replace_column_names import replace_column_names


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


performance_file = pl.Path("saves/performance.csv")

performance = pd.read_csv(performance_file)

performance_agg = performance.groupby(["function", "feature"])
performance_agg = performance_agg.agg({"error": "median"})
performance_agg = performance_agg.reset_index()

performance_agg.loc[performance_agg["feature"] == "poreSizeBeta2"]
performance_agg.loc[performance_agg["feature"] == "recessionCoeff"]
performance_agg.loc[performance_agg["feature"] == "degreeDayFactor"]

performance_agg2 = performance_agg.groupby(["feature"])
performance_agg2 = performance_agg2.agg({"error": "median"})
performance_agg2 = performance_agg2.reset_index()

performance_agg2.loc[performance_agg2["feature"] == "poreSizeBeta1"]
performance_agg2.loc[performance_agg2["feature"] == "recessionCoeff"]

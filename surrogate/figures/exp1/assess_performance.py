import pathlib as pl
import pandas as pd


def q25(x):
    return x.quantile(0.25)


def q75(x):
    return x.quantile(0.75)


save_dir = pl.Path("saves")

performance_file = save_dir / "performance.csv"
performance = pd.read_csv(performance_file)

assessment = performance.agg({"error": ["median", q25, q75]})
assessment.loc["qrange"] = assessment.loc["q75"] - assessment.loc["q25"]
print(assessment)
total_median = assessment.loc["median"].values[0]
print(total_median)

assessment = performance.groupby(["function"])
assessment = assessment.agg({"error": ["median", q25, q75]})
assessment.columns = ["median", "q25", "q75"]
assessment["qrange"] = assessment["q75"] - assessment["q25"]
assessment = assessment.sort_values(by="median")
print(assessment.iloc[[0, -1]])
function_uncertainty = assessment["median"].std()
print(function_uncertainty, function_uncertainty / total_median * 100)

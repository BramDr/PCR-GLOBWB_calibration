import pathlib as pl
import itertools as it

import pandas as pd

save_dir = pl.Path("saves")
module_dirs = [pl.Path("landsurface/saves"), pl.Path("routing/saves")]
out_dir = pl.Path("saves")
subset = "test"
dataset = "output"

pairs_file = save_dir / "pairs.csv"
pairs = pd.read_csv(pairs_file)

statss = []
for module_dir in module_dirs:
    stats_file = module_dir / f"stats.parquet"
    stats = pd.read_parquet(stats_file)
    statss.append(stats)
stats = pd.concat(statss)

stats = stats.reset_index()
stats = stats.pivot(
    index=["source", "sample"], columns=["feature"], values=["mean", "std"]
)

diffss = {}

combinations = it.product(
    ["setup", "predict"], stats.columns.levels[0], stats.columns.levels[1]
)
for mode, agg, feature in combinations:
    print(f"mode: {mode}, agg: {agg}, feature: {feature}")
    values = stats.loc[(mode, slice(None))][(agg, feature)]
    values_from = values.loc[pairs["nn_from"]].values
    values_to = values.loc[pairs["nn_to"]].values
    values_fd = (values_to - values_from) / pairs["param_delta"].values
    diffs = pd.DataFrame(
        {
            "difference": values_fd,
        }
    )
    diffss[(mode, agg, feature)] = diffs
diffs = pd.concat(diffss, names=["mode", "agg", "feature", "index"], axis=0)

diffs_out = out_dir / f"diffs.parquet"
diffs_out.parent.mkdir(parents=True, exist_ok=True)
diffs.to_parquet(diffs_out, index=True)

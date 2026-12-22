import pathlib as pl

import pandas as pd

out_dir = pl.Path("saves")
variability = pd.read_parquet(out_dir / "variability.parquet")

for level in ["feature", "function", None]:
    groups = ["experiment"] if level is None else ["experiment", level]
    summary = variability.groupby(groups, sort=False).median().round(2)
    name = level or "overall"
    print(f"\n{name}")
    print((summary if level is None else summary.unstack("experiment")).to_string())
    summary.to_csv(out_dir / f"compare_{name}.csv")

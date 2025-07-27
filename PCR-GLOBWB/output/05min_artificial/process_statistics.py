import pathlib as pl
import sys

import pandas as pd
import xarray as xr

selected_domain = None
if sys.argv[0] == pl.Path(__file__).name:
    if len(sys.argv) > 1:
        selected_domain = sys.argv[1]

prepare_dir = pl.Path("../../../surrogate/prepare/saves")
simulation_dir = pl.Path("domains")
out_dir = pl.Path("statistics")

variables = [
    "runoff",
    "snowCoverSWE",
    "storUppTotal",
    "totalWaterStorageThickness",
    "totLandSurfaceActuaET",
    "discharge",
    "surfaceWaterInf",
    "waterBodyActEvaporation",
    "surfaceWaterStorage",
]

cells_file = prepare_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

domains = [d.stem for d in simulation_dir.iterdir() if d.is_dir()]
domains = sorted(domains)

if selected_domain is not None:
    assert (
        selected_domain in domains
    ), f"Selected domain {selected_domain} not in {domains}"

domain = domains[0]
for domain in domains:
    if selected_domain is not None:
        if domain != selected_domain:
            continue
    print(f"domain: {domain}")

    domain_cells = cells.loc[cells["domain"] == domain]

    statistic_dfs = []

    variable = variables[0]
    for variable in variables:
        print(f"variable: {variable}")

        statistics_out = out_dir / domain / f"{variable}_stats.parquet"
        if statistics_out.exists():
            print(f"statistics_out exists: {statistics_out}")
            continue

        variable_file = (
            simulation_dir
            / domain
            / "netcdf"
            / f"{variable}_dailyTot_output.nc"
        )

        with xr.open_dataarray(variable_file) as dataarray:
            mean = dataarray.mean(dim="time", skipna=True)
            std = dataarray.std(dim="time", skipna=True)
        means = mean.values[domain_cells["local_y"], domain_cells["local_x"]]
        stds = std.values[domain_cells["local_y"], domain_cells["local_x"]]

        statistics = {"mean": means, "std": stds}
        statistic_df = pd.DataFrame(statistics, index=domain_cells.index)

        statistics_tmp = statistics_out.with_suffix(
            f".tmp{statistics_out.suffix}"
        )
        statistics_tmp.parent.mkdir(parents=True, exist_ok=True)
        statistic_df.to_parquet(statistics_tmp, index=True)
        statistics_tmp.rename(statistics_out)

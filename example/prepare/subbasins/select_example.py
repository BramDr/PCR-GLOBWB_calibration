import pathlib as pl

import pandas as pd

save_dirs = {
    pl.Path("../../../surrogate/prepare/subbasins/saves"): pl.Path("saves"),
}
stations = {
    "test": [3587, 2465],
    "train": [908, 703],
    "validate": [1009, 1603],
}

save_dir, out_dir = list(save_dirs.items())[0]
for save_dir, out_dir in save_dirs.items():
    print(f"save_dir: {save_dir}")

    stations_file = save_dir / "stations.parquet"
    stations_df = pd.read_parquet(stations_file)

    subset_stations_df = stations_df[
        stations_df.index.isin([s for sl in stations.values() for s in sl])
    ]

    stations_out = out_dir / "stations.parquet"
    subset_stations_df.to_parquet(stations_out)

    cells_files = save_dir.rglob("cells.parquet")
    cells_files = sorted(cells_files)

    cells_file = cells_files[0]
    for cells_file in cells_files:
        print(f"cells_file: {cells_file}")

        ldd_file = cells_file.with_name("ldd.parquet")

        cells = pd.read_parquet(cells_file)
        ldd = pd.read_parquet(ldd_file)

        subset = cells["subset"].iloc[0]

        subset_stations = stations[subset]

        subset_cells = cells[cells["subset"] == subset]
        subset_cells = subset_cells.loc[
            subset_cells["station"].isin(subset_stations)
        ]
        subset_ldd = ldd.loc[subset_cells.index]

        out_subset_dir = out_dir / cells_file.parent.relative_to(save_dir)
        out_subset_dir.mkdir(parents=True, exist_ok=True)

        cells_out = out_subset_dir / "cells.parquet"
        subset_cells.to_parquet(cells_out)

        ldd_out = out_subset_dir / "ldd.parquet"
        subset_ldd.to_parquet(ldd_out)

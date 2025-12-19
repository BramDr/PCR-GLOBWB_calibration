import pathlib as pl

import pandas as pd

save_dirs = {
    pl.Path("saves"): pl.Path(
        "saves_developset"
    ),
}
nsamples = 128

save_dir, out_dir = list(save_dirs.items())[0]
for save_dir, out_dir in save_dirs.items():
    print(f"save_dir: {save_dir}")
    
    cells_file = save_dir / "cells.parquet"
    cells = pd.read_parquet(cells_file)

    ldd_file = save_dir / "ldd.parquet"
    ldd = pd.read_parquet(ldd_file)
    
    subsets = cells["subset"].unique()
    subsets = sorted(subsets)

    subset_cellss = []
    subset_ldds = []

    subset = subsets[0]
    for subset in subsets:
        print(f"subset: {subset}")

        subset_cells = cells[cells["subset"] == subset]
        subset_cells = subset_cells.iloc[:nsamples]
        subset_ldd = ldd.loc[subset_cells.index]
        
        subset_cellss.append(subset_cells)
        subset_ldds.append(subset_ldd)
    
    cells = pd.concat(subset_cellss, axis=0)
    ldd = pd.concat(subset_ldds, axis=0)

    cells_out = out_dir / "cells.parquet"
    cells_out.parent.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(cells_out)

    ldd_out = out_dir / "ldd.parquet"
    ldd_out.parent.mkdir(parents=True, exist_ok=True)
    ldd.to_parquet(ldd_out)
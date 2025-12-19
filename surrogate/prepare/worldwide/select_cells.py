import pathlib as pl

import pandas as pd

base_dir = pl.Path("../saves")
out_dir = pl.Path("saves")
seed = 19920223

base_fraction = 1 / 32
test_fraction = 1 / 3
validate_fraction = 1 / 4

cells_file = base_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = base_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

subset_nsamples = int(cells.index.size * base_fraction)
test_nsamples = int(subset_nsamples * test_fraction)
train_nsamples = subset_nsamples - test_nsamples
train_validate_nsamples = int(train_nsamples * validate_fraction)
train_train_nsamples = train_nsamples - train_validate_nsamples

subset_cells = cells.sample(n=subset_nsamples, random_state=seed, axis=0)

train_cells = subset_cells.sample(n=train_train_nsamples, random_state=seed, axis=0)
subset_cells = subset_cells.drop(train_cells.index, axis=0)
train_cells = train_cells.sort_index()

validate_cells = subset_cells.sample(
    n=train_validate_nsamples, random_state=seed, axis=0
)
subset_cells = subset_cells.drop(validate_cells.index, axis=0)
validate_cells = validate_cells.sort_index()

test_cells = subset_cells.sample(n=test_nsamples, random_state=seed, axis=0)
subset_cells = subset_cells.drop(test_cells.index, axis=0)
test_cells = test_cells.sort_index()

print(
    "samples {}: train {}, validate {} and test {}".format(
        subset_nsamples,
        train_cells.index.size,
        validate_cells.index.size,
        test_cells.index.size,
    )
)

# train_cells_out = out_dir / 'train' / 'cells.parquet'
# train_cells_out.parent.mkdir(parents=True, exist_ok=True)
# train_cells.to_parquet(train_cells_out)

# validate_cells_out = out_dir / 'validate' / 'cells.parquet'
# validate_cells_out.parent.mkdir(parents=True, exist_ok=True)
# validate_cells.to_parquet(validate_cells_out)

# test_cells_out = out_dir / 'test' / 'cells.parquet'
# test_cells_out.parent.mkdir(parents=True, exist_ok=True)
# test_cells.to_parquet(test_cells_out)

train_cells["subset"] = "train"
validate_cells["subset"] = "validate"
test_cells["subset"] = "test"
subset_cells = pd.concat([train_cells, validate_cells, test_cells])
subset_cells = subset_cells.sort_index()

subset_cells_out = out_dir / "cells.parquet"
subset_cells_out.parent.mkdir(parents=True, exist_ok=True)
subset_cells.to_parquet(subset_cells_out)

subset_ldd = ldd.loc[subset_cells.index.unique()].copy()
subset_ldd = subset_ldd.sort_index()

subset_ldd_out = out_dir / f"ldd.parquet"
subset_ldd_out.parent.mkdir(parents=True, exist_ok=True)
subset_ldd.to_parquet(subset_ldd_out)

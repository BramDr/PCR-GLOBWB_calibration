import pathlib as pl
import pcraster as pcr
import numpy as np
import pandas as pd

base_dir = pl.Path("../saves")
out_dir = pl.Path("saves")
seed = 19920223

routing_type = 0
base_fraction = 1 / 64
test_fraction = 1 / 3
validate_fraction = 1 / 4
nbins = 5

cells_file = base_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)
cells_columns = cells.columns

accumulation_file = base_dir / "accumulation.map"
pcr.setclone(str(accumulation_file))
accumulation = pcr.readmap(str(accumulation_file))
accumulation = pcr.pcr2numpy(accumulation, np.nan)

waterbody_type_file = base_dir / "waterbody_type.map"
pcr.setclone(str(waterbody_type_file))
waterbody_type = pcr.readmap(str(waterbody_type_file))
waterbody_type = pcr.pcr2numpy(waterbody_type, 0)

waterbody_out_file = base_dir / "waterbody_out.map"
pcr.setclone(str(waterbody_out_file))
waterbody_out = pcr.readmap(str(waterbody_out_file))
waterbody_out = pcr.pcr2numpy(waterbody_out, 0)

cells["accumulation"] = accumulation[cells["global_y"], cells["global_x"]]
cells["waterbody_type"] = waterbody_type[cells["global_y"], cells["global_x"]]
cells["waterbody_out"] = waterbody_out[cells["global_y"], cells["global_x"]]

cells = cells.loc[cells["waterbody_type"] == routing_type]
if routing_type != 0:
    cells = cells.loc[cells["waterbody_out"] == 1]

cells["bin"] = pd.cut(cells["accumulation"], nbins)

train_cells_list = []
validate_cells_list = []
test_cells_list = []
transfer_nsamples = 0

bin_index = list(reversed(cells["bin"].unique()))[0]
for bin_index in reversed(cells["bin"].unique()):

    bin_cells = cells.loc[cells["bin"] == bin_index]
    bin_fraction = 1 / nbins

    subset_nsamples = int(cells.index.size * bin_fraction * base_fraction)
    subset_nsamples += transfer_nsamples

    transfer_nsamples = max(0, subset_nsamples - bin_cells.index.size)
    print(f"Transfer {transfer_nsamples} out of {subset_nsamples} cells")
    if transfer_nsamples > 0:
        subset_nsamples = bin_cells.index.size

    test_nsamples = int(subset_nsamples * test_fraction)
    train_nsamples = subset_nsamples - test_nsamples
    train_validate_nsamples = int(train_nsamples * validate_fraction)
    train_train_nsamples = train_nsamples - train_validate_nsamples

    subset_cells = bin_cells.sample(
        n=subset_nsamples, random_state=seed, axis=0
    )

    train_cells = subset_cells.sample(
        n=train_train_nsamples, random_state=seed, axis=0
    )
    subset_cells = subset_cells.drop(train_cells.index, axis=0)

    validate_cells = subset_cells.sample(
        n=train_validate_nsamples, random_state=seed, axis=0
    )
    subset_cells = subset_cells.drop(validate_cells.index, axis=0)

    test_cells = subset_cells.sample(
        n=test_nsamples, random_state=seed, axis=0
    )
    subset_cells = subset_cells.drop(test_cells.index, axis=0)

    train_cells_list.append(train_cells.copy())
    validate_cells_list.append(validate_cells.copy())
    test_cells_list.append(test_cells.copy())

train_cells = pd.concat(train_cells_list)
train_cells = train_cells[cells_columns]
train_cells = train_cells.sort_index()

validate_cells = pd.concat(validate_cells_list)
validate_cells = validate_cells[cells_columns]
validate_cells = validate_cells.sort_index()

test_cells = pd.concat(test_cells_list)
test_cells = test_cells[cells_columns]
test_cells = test_cells.sort_index()

print(
    "samples: train {}, validate {} and test {}".format(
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

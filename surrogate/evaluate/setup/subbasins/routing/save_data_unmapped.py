import pathlib as pl

from evaluate.utils.save_dataset_spatial_names import (
    save_dataset_spatial_names,
)

prepare_dir = pl.Path("../../../../prepare/saves")
setup_dir = pl.Path("../../../../setup/subbasins/routing/saves")
out_dir = pl.Path("saves_unmapped")

save_dataset_spatial_names(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="input",
)

save_dataset_spatial_names(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="output",
)

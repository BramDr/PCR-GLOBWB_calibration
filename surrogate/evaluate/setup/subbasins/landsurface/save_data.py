import pathlib as pl

from evaluate.utils.save_dataset_spatial_names import (
    save_dataset_spatial_names,
)

prepare_dir = pl.Path("../../../../prepare/saves")
setup_dir = pl.Path("../../../../setup/subbasins/landsurface/saves_developset")
out_dir = pl.Path("saves")

save_dataset_spatial_names(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="input",
    map_waterbodies=False,
)

save_dataset_spatial_names(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="output",
    map_waterbodies=False,
)

import pathlib as pl

from evaluate.utils.save_dataset_spatial import save_dataset_spatial

prepare_dir = pl.Path("../../../prepare/saves")
setup_dir = pl.Path("../../../setup/world/saves")
out_dir = pl.Path("saves")

save_dataset_spatial(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="input",
    map_waterbodies=False,
)

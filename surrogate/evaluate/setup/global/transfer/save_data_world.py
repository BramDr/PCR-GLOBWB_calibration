import pathlib as pl

from evaluate.utils.save_dataset_spatial import save_dataset_spatial

prepare_dir = pl.Path("../../../../prepare/saves")
setup_dir = pl.Path("../../../../setup/transfer/transfer/saves_world")
out_dir = pl.Path("saves_world")

save_dataset_spatial(
    prepare_dir=prepare_dir,
    data_dir=setup_dir,
    out_dir=out_dir,
    dataset="output",
    map_waterbodies=False,
)

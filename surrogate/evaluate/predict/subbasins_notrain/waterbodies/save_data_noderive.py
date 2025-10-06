import pathlib as pl

from evaluate.utils.save_dataset_spatial_names import (
    save_dataset_spatial_names,
)

prepare_dir = pl.Path("../../../../prepare/saves")
predict_dir = pl.Path(
    "../../../../predict/subbasins_notrain/waterbodies/saves_noderive"
)
out_dir = pl.Path("saves_noderive")

save_dataset_spatial_names(
    prepare_dir=prepare_dir,
    data_dir=predict_dir,
    out_dir=out_dir,
    dataset="output",
    map_waterbodies=True,
)

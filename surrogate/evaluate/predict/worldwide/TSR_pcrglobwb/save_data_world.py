import pathlib as pl

from evaluate.utils.save_dataset_spatial import save_dataset_spatial

prepare_dir = pl.Path("../../../../prepare/saves")
predict_dir = pl.Path(
    "../../../../predict/worldwide/TSR_pcrglobwb/saves_world"
)
out_dir = pl.Path("saves_world")

save_dataset_spatial(
    prepare_dir=prepare_dir,
    data_dir=predict_dir,
    out_dir=out_dir,
    dataset="output",
)

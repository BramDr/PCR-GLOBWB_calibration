import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetHistogram import SaveDatasetHistogram
from evaluate.utils.SaveDatasetSpatial import SaveDatasetSpatial

prepare_dir = pl.Path("../../../../prepare/subbasins/saves")
setup_dir = pl.Path("../../../../setup/subbasins/transfer/saves")
out_dir = pl.Path("saves")

histogram = SaveDatasetHistogram(out_dir=out_dir)
spatial = SaveDatasetSpatial(
    prepare_dir=prepare_dir,
    out_dir=out_dir,
    statistics=["mean"],
    add_prepare_subset=True,
    select_cells_station=True,
)

save_dataset(
    data_dir=setup_dir,
    dataset="output",
    functions=[
        histogram,
        spatial,
    ],
)

save_dataset(
    data_dir=setup_dir,
    dataset="input",
    functions=[
        histogram,
        spatial,
    ],
)

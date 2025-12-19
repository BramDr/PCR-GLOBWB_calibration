import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetSpatial import SaveDatasetSpatial
from evaluate.utils.SaveDatasetMap import SaveDatasetMap

prepare_dir = pl.Path("../../../prepare/saves")
setup_dir = pl.Path("../../../setup/world/saves")
out_dir = pl.Path("saves")

map = SaveDatasetMap(
    prepare_dir=prepare_dir,
    out_dir=out_dir,
    resolution=5 / 60,  # 5 arc-minutes
)
spatial = SaveDatasetSpatial(
    prepare_dir=prepare_dir,
    out_dir=out_dir,
    statistics=["mean"],
)

save_dataset(
    data_dir=setup_dir,
    dataset="input",
    functions=[map, spatial],
)

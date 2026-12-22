import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetSpatial import SaveDatasetSpatial

prepare_dir = pl.Path("../../../prepare/saves")
predict_dir = pl.Path("../../../predict/exp3c_equifinality/saves_world")
out_dir = pl.Path("saves_world")

spatial = SaveDatasetSpatial(
    prepare_dir=prepare_dir,
    out_dir=out_dir,
    statistics=["mean"],
)

save_dataset(
    data_dir=predict_dir,
    dataset="output",
    functions=[spatial],
)

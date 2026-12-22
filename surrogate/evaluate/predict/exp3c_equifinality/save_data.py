import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetHistogram import SaveDatasetHistogram

predict_dir = pl.Path("../../../predict/exp3c_equifinality/saves")
out_dir = pl.Path("saves")

hist = SaveDatasetHistogram(out_dir=out_dir)

save_dataset(
    data_dir=predict_dir,
    dataset="output",
    functions=[hist],
)

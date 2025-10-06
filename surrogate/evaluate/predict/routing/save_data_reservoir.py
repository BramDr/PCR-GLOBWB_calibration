import pathlib as pl

from evaluate.utils.save_dataset_timeseries import save_dataset_timeseries

predict_dir = pl.Path("../../../predict/routing/saves_reservoir")
out_dir = pl.Path("saves_reservoir")

save_dataset_timeseries(
    data_dir=predict_dir, out_dir=out_dir, dataset="output"
)

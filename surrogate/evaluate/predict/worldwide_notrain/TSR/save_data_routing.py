import pathlib as pl

from evaluate.utils.save_dataset_timeseries import save_dataset_timeseries

predict_dir = pl.Path("../../../../predict/global_notrain/TSR/saves/routing")
out_dir = pl.Path("saves/routing")

save_dataset_timeseries(
    data_dir=predict_dir, out_dir=out_dir, dataset="output"
)

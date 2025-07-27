import pathlib as pl

from evaluate.utils.plot_dataset_timeseries import plot_dataset_timeseries

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

plot_dataset_timeseries(save_dir=save_dir, out_dir=out_dir, dataset="input")

plot_dataset_timeseries(save_dir=save_dir, out_dir=out_dir, dataset="output")

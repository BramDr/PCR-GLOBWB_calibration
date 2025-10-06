import pathlib as pl

from evaluate.utils.save_dataset_timeseries import save_dataset_timeseries

setup_dir = pl.Path("../../../../setup/worldwide/landsurface/saves")
out_dir = pl.Path("saves")

save_dataset_timeseries(data_dir=setup_dir, out_dir=out_dir, dataset="input")

save_dataset_timeseries(data_dir=setup_dir, out_dir=out_dir, dataset="output")

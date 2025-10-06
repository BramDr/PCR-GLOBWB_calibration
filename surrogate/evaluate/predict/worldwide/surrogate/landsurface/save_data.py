import pathlib as pl

from evaluate.utils.save_dataset_timeseries import save_dataset_timeseries

predict_dir = pl.Path("../../../../../predict/worldwide/surrogate/landsurface/saves")
out_dir = pl.Path("saves")

save_dataset_timeseries(data_dir=predict_dir, out_dir=out_dir, dataset="output")

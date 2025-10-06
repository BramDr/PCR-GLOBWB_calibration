import pathlib as pl

from evaluate.utils.save_dataset_histogram import save_dataset_histogram

predict_dir = pl.Path("../../../../predict/subbasins/transfer/saves_transfer")
out_dir = pl.Path("saves_transfer")

save_dataset_histogram(data_dir=predict_dir, out_dir=out_dir, dataset="output")

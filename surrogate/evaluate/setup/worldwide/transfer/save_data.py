import pathlib as pl

from evaluate.utils.save_dataset_histogram import save_dataset_histogram

setup_dir = pl.Path("../../../../setup/worldwide/transfer/saves")
out_dir = pl.Path("saves")

save_dataset_histogram(data_dir=setup_dir, out_dir=out_dir, dataset="input")

save_dataset_histogram(data_dir=setup_dir, out_dir=out_dir, dataset="output")

import pathlib as pl

from evaluate.utils.plot_dataset_histogram import plot_dataset_histogram

save_dir = pl.Path("saves_artificial")
out_dir = pl.Path("saves_artificial")

plot_dataset_histogram(save_dir=save_dir, out_dir=out_dir, dataset="output")

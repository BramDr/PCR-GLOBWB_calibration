import pathlib as pl

from evaluate.utils.plot_dataset_spatial import plot_dataset_spatial

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

plot_dataset_spatial(save_dir=save_dir, out_dir=out_dir, dataset="input")

import pathlib as pl

from evaluate.utils.plot_dataset_spatial import plot_dataset_spatial

save_dir = pl.Path("saves_world")
out_dir = pl.Path("saves_world")

plot_dataset_spatial(
    save_dir=save_dir, out_dir=out_dir, dataset="output", statistics=["mean"]
)

import pathlib as pl

from evaluate.utils.plot_dataset_spatial_names import (
    plot_dataset_spatial_names,
)

save_dir = pl.Path("saves_unmapped")
out_dir = pl.Path("saves_unmapped")

plot_dataset_spatial_names(
    save_dir=save_dir, out_dir=out_dir, dataset="input", statistics=["mean"]
)

plot_dataset_spatial_names(
    save_dir=save_dir, out_dir=out_dir, dataset="output", statistics=["mean"]
)

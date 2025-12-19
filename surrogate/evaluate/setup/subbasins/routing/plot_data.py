import pathlib as pl

from evaluate.utils.plot_dataset_histogram import plot_dataset_histogram
from evaluate.utils.plot_dataset_spatial import plot_dataset_spatial
from evaluate.utils.plot_dataset_timeseries import plot_dataset_timeseries
from evaluate.utils.plot_dataset_map import plot_dataset_map

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

plot_dataset_timeseries(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
)

plot_dataset_histogram(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
)

plot_dataset_map(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
)

plot_dataset_spatial(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
    statistics=["mean"],
)

plot_dataset_timeseries(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
)

plot_dataset_histogram(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
)

plot_dataset_map(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
)

plot_dataset_spatial(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
    statistics=["mean"],
)

import pathlib as pl

from evaluate.utils.plot_dataset_historgram import plot_dataset_historgram

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

plot_dataset_historgram(save_dir=save_dir, out_dir=out_dir, dataset="input")

plot_dataset_historgram(save_dir=save_dir, out_dir=out_dir, dataset="output")

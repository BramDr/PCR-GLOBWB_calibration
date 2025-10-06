import pathlib as pl

from evaluate.utils.save_dataset_histogram import save_dataset_histogram

predict_dir = pl.Path("../../../../predict/global_notrain/TSR/saves/transfer")
out_dir = pl.Path("saves/transfer")

save_dataset_histogram(data_dir=predict_dir, out_dir=out_dir, dataset="output")

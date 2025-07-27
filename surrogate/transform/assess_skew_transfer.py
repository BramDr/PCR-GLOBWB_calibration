import pathlib as pl

from transform.utils.assess_dataset_skew import assess_dataset_skew

save_dir = pl.Path("transfer/saves")
out_dir = pl.Path(".")
model = "transfer"

out_model_dir = out_dir / model / "saves"

assess_dataset_skew(save_dir=save_dir, out_dir=out_model_dir, dataset="input")

assess_dataset_skew(save_dir=save_dir, out_dir=out_model_dir, dataset="output")

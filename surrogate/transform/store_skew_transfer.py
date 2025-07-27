import pathlib as pl

from transform.utils.store_dataset_skew import store_dataset_skew

out_dir = pl.Path(".")
model = "transfer"

out_model_dir = out_dir / model / "saves"

setup_dir = pl.Path("../setup/transfer/transfer/saves")
store_dataset_skew(setup_dir=setup_dir, out_dir=out_model_dir, dataset="input")

setup_dir = pl.Path("../setup/transfer/transfer/saves_artificial")
store_dataset_skew(
    setup_dir=setup_dir, out_dir=out_model_dir, dataset="output"
)

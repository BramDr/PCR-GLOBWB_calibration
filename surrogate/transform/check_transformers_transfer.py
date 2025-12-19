import pathlib as pl

from transform.utils.check_dataset_transformers import (
    check_dataset_transformers,
)

save_dir = pl.Path(".")
model = "transfer"

save_model_dir = save_dir / model / "saves"

setup_dir = pl.Path("../setup/transfer/saves")
check_dataset_transformers(
    setup_dir=setup_dir,
    save_dir=save_model_dir,
    dataset="input",
)

setup_dir = pl.Path("../setup/transfer/saves_artificial")
check_dataset_transformers(
    setup_dir=setup_dir,
    save_dir=save_model_dir,
    dataset="output",
)

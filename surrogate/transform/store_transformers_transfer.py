import pathlib as pl
import warnings

from transform.utils.store_dataset_transformers import (
    store_dataset_transformers,
)

save_dir = pl.Path(".")
out_dir = pl.Path(".")
model = "transfer"
transformer_types = ["standard"]

save_model_dir = save_dir / model / "saves"
out_model_dir = out_dir / model / "saves"

setup_dir = pl.Path("../setup/worldwide/transfer/saves")
with warnings.catch_warnings():
    warnings.simplefilter("error")
    store_dataset_transformers(
        setup_dir=setup_dir,
        save_dir=save_model_dir,
        out_dir=out_model_dir,
        dataset="input",
        transformer_types=transformer_types,
        force_output=True,
    )

setup_dir = pl.Path("../setup/worldwide/transfer/saves_artificial")
with warnings.catch_warnings():
    store_dataset_transformers(
        setup_dir=setup_dir,
        save_dir=save_model_dir,
        out_dir=out_model_dir,
        dataset="output",
        transformer_types=transformer_types,
        force_output=True,
    )

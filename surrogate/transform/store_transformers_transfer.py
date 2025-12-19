import pathlib as pl
import warnings
import pandas as pd

from transform.utils.store_dataset_transformers import (
    store_dataset_transformers,
)

prepare_dir = pl.Path("../prepare/input/")
save_dir = pl.Path(".")
out_dir = pl.Path(".")
model = "transfer"
transformer_types = ["standard"]

limits_file = prepare_dir / "parameters" / "limits.csv"
limits = pd.read_csv(limits_file, index_col=0)
limits = limits.to_dict(orient="index")
limits = {k: (v["min"], v["max"]) for k, v in limits.items()}

save_model_dir = save_dir / model / "saves"
out_model_dir = out_dir / model / "saves"

setup_dir = pl.Path("../setup/transfer/saves")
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

setup_dir = pl.Path("../setup/transfer/saves_artificial")
with warnings.catch_warnings():
    store_dataset_transformers(
        setup_dir=setup_dir,
        save_dir=save_model_dir,
        out_dir=out_model_dir,
        dataset="output",
        transformer_types=transformer_types,
        limits=limits,
        force_output=True,
    )

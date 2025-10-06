import pathlib as pl
import warnings

from transform.utils.store_dataset_transformers import (
    store_dataset_transformers,
)

setup_dirs = [
    # pl.Path("../setup/landsurface/saves"),
    # pl.Path("../setup/river/saves"),
    # pl.Path("../setup/lake/saves"),
    # pl.Path("../setup/reservoir/saves"),
    pl.Path("../setup/routing/saves"),
]
save_dir = pl.Path(".")
out_dir = pl.Path(".")
transformer_types = [
    "standard",
    "sqrt_standard",
    "sq_standard",
    "curt_standard",
    "cu_standard",
    "log_standard",
    "log10_standard",
    "log2_standard",
]

setup_dir = setup_dirs[0]
for setup_dir in setup_dirs:
    model = setup_dir.parent.stem
    print(f"model: {model}")

    save_model_dir = save_dir / model / "saves"
    out_model_dir = out_dir / model / "saves"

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

        store_dataset_transformers(
            setup_dir=setup_dir,
            save_dir=save_model_dir,
            out_dir=out_model_dir,
            dataset="output",
            transformer_types=transformer_types,
            force_output=True,
        )

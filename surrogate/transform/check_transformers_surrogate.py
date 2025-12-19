import pathlib as pl

from transform.utils.check_dataset_transformers import (
    check_dataset_transformers,
)

setup_dirs = [
    pl.Path("../setup/landsurface/saves"),
    pl.Path("../setup/routing/saves"),
]
save_dir = pl.Path(".")

setup_dir = setup_dirs[0]
for setup_dir in setup_dirs:
    model = setup_dir.parent.stem
    print(f"model: {model}")

    save_model_dir = save_dir / model / "saves"

    check_dataset_transformers(
        setup_dir=setup_dir,
        save_dir=save_model_dir,
        dataset="input",
    )

    check_dataset_transformers(
        setup_dir=setup_dir,
        save_dir=save_model_dir,
        dataset="output",
    )

import pathlib as pl

from transform.utils.store_dataset_skew import store_dataset_skew

setup_dirs = [
    # pl.Path("../setup/landsurface/saves"),
    # pl.Path("../setup/river/saves"),
    # pl.Path("../setup/lake/saves"),
    # pl.Path("../setup/reservoir/saves"),
    pl.Path("../setup/routing/saves"),
]
out_dir = pl.Path(".")

setup_dir = setup_dirs[0]
for setup_dir in setup_dirs:
    model = setup_dir.parent.stem
    print(f"model: {model}")

    out_model_dir = out_dir / model / "saves"

    store_dataset_skew(
        setup_dir=setup_dir, out_dir=out_model_dir, dataset="input"
    )

    store_dataset_skew(
        setup_dir=setup_dir, out_dir=out_model_dir, dataset="output"
    )

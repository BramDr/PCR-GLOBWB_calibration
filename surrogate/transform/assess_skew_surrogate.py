import pathlib as pl

from transform.utils.assess_dataset_skew import assess_dataset_skew

save_dirs = [
    # pl.Path("landsurface/saves"),
    # pl.Path("river/saves"),
    # pl.Path("lake/saves"),
    # pl.Path("reservoir/saves"),
    pl.Path("routing/saves"),
]
out_dir = pl.Path(".")

save_dir = save_dirs[0]
for save_dir in save_dirs:
    model = save_dir.parent.stem
    print(f"model: {model}")

    out_model_dir = out_dir / model / "saves"

    assess_dataset_skew(
        save_dir=save_dir, out_dir=out_model_dir, dataset="input"
    )

    assess_dataset_skew(
        save_dir=save_dir, out_dir=out_model_dir, dataset="output"
    )

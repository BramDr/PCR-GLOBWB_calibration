import pathlib as pl

from evaluate.utils.compare_dataset_timeseries import (
    compare_dataset_timeseries,
)
from evaluate.utils.compare_dataset_histogram import (
    compare_dataset_histogram,
)

save_dir = pl.Path("saves")
other_dir = pl.Path("../../../../setup/worldwide/landsurface/saves")
out_dir = pl.Path("saves")

save_dataset_dirs = save_dir.rglob(f"output/")
save_dataset_dirs = sorted(save_dataset_dirs)

# save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)

    print(f"dataset_dir: {dataset_dir}")

    parts = dataset_dir.parts

    other_dataset_dir = other_dir / "/".join(parts[:-3]) / parts[-1]
    out_dataset_dir = out_dir / dataset_dir

    compare_dataset_timeseries(
        data_dirs={
            "predict": save_dataset_dir,
            "setup": other_dataset_dir,
        },
        out_dir=out_dataset_dir,
    )

    compare_dataset_histogram(
        data_dirs={
            "predict": save_dataset_dir,
            "setup": other_dataset_dir,
        },
        out_dir=out_dataset_dir,
        log_y_scale=True,
    )

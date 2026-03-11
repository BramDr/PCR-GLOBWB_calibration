import pathlib as pl

from evaluate.utils.compare_dataset_timeseries import (
    compare_dataset_timeseries,
)
from evaluate.utils.compare_dataset_histogram import (
    compare_dataset_histogram,
)

save_dir = pl.Path("saves")
setup_dir = pl.Path("../../../../setup/worldwide/landsurface/saves")
surrogate_dir = pl.Path(
    "../../../../predict/worldwide/surrogate/landsurface/saves"
)
artificial_dir = pl.Path(
    "../../../../predict/worldwideArtificial/surrogate/landsurface/saves"
)
out_dir = pl.Path("saves")

save_dataset_dirs = save_dir.rglob(f"output/")
save_dataset_dirs = sorted(save_dataset_dirs)

# save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)

    print(f"dataset_dir: {dataset_dir}")

    setup_dataset_dir = setup_dir / dataset_dir
    surrogate_dataset_dir = surrogate_dir / dataset_dir
    artificial_dataset_dir = (
        artificial_dir / dataset_dir.parts[0] / dataset_dir.parts[-1]
    )
    out_dataset_dir = out_dir / dataset_dir

    compare_dataset_timeseries(
        data_dirs={
            "predict": save_dataset_dir,
            "setup": setup_dataset_dir,
            "surrogate": surrogate_dataset_dir,
            "artificial": artificial_dataset_dir,
        },
        out_dir=out_dataset_dir,
    )

    compare_dataset_histogram(
        data_dirs={
            "predict": save_dataset_dir,
            "setup": setup_dataset_dir,
            "surrogate": surrogate_dataset_dir,
            "artificial": artificial_dataset_dir,
        },
        out_dir=out_dataset_dir,
        log_y_scale=True,
    )

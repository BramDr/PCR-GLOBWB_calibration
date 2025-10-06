import pathlib as pl

from evaluate.utils.compare_dataset_spatial_names import (
    compare_dataset_spatial_names,
)

save_dir = pl.Path("saves/landsurface")
other_dir = pl.Path("../../../setup/subbasins/landsurface/saves")
out_dir = pl.Path("saves/landsurface")

save_dataset_dirs = save_dir.rglob(f"output/")
save_dataset_dirs = sorted(save_dataset_dirs)

# save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)

    print(f"dataset_dir: {dataset_dir}")

    parts = dataset_dir.parts
    other_dataset_dir = other_dir / "/".join(parts[:3]) / dataset_dir.name
    out_dataset_dir = out_dir / dataset_dir

    compare_dataset_spatial_names(
        save_dir=save_dataset_dir,
        save_type="predict",
        other_dir=other_dataset_dir,
        other_type="setup",
        out_dir=out_dataset_dir,
        statistics=["mean"],
    )

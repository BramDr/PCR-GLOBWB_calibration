import pathlib as pl

from evaluate.utils.compare_dataset_map import compare_dataset_map

save_dir = pl.Path("saves_world")
setup_dir = pl.Path("../../setup/transfer/saves_world")
out_dir = pl.Path("saves_world")

save_dataset_dirs = save_dir.rglob(f"output/")
save_dataset_dirs = sorted(save_dataset_dirs)

# save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)

    print(f"dataset_dir: {dataset_dir}")

    parts = dataset_dir.parts
    setup_dataset_dir = setup_dir / "/".join(parts[:2]) / dataset_dir.name
    out_dataset_dir = out_dir / dataset_dir

    compare_dataset_map(
        save_dir=save_dataset_dir,
        save_type="predict",
        other_dir=setup_dataset_dir,
        other_type="setup",
        out_dir=out_dataset_dir,
    )

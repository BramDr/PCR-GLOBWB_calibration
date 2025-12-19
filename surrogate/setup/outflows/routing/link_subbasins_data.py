import pathlib as pl
import os

save_dir = pl.Path("../../subbasins/routing/saves")
out_dir = pl.Path("saves")
datasets = ["input", "output"]

correct_features = [
    "routing_area_count_agg",
    "routing_waterbody_type_agg",
    "routing_waterbody_area_agg",
    "routing_waterbody_capacity_agg",
    "routing_waterbody_fraction_agg",
    "routing_area_sum_agg",
]

dataset = datasets[0]
for dataset in datasets:
    print(f"dataset: {dataset}")

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        save_files = [
            f
            for f in save_dataset_dir.rglob("*")
            if f.is_file() and not f.is_symlink()
        ]
        save_files = sorted(save_files)

        exclude_files = []

        save_file = save_files[0]
        for save_file in save_files:
            if "_flux" in save_file.stem or "_mean" in save_file.stem:
                exclude_files.append(save_file)
                continue
            for feature in correct_features:
                if save_file.stem == f"{feature}":
                    exclude_files.append(save_file)
                    break
                if save_file.stem == f"{feature}_meta":
                    exclude_files.append(save_file)
                    break
        save_files = [f for f in save_files if f not in exclude_files]

        if len(save_files) == 0:
            continue

        # create simlinks between save_files and out_files
        save_file = save_files[0]
        for save_file in save_files:
            save_out = out_dir / save_file.relative_to(save_dir)
            if save_out.exists():
                if save_out.is_symlink():
                    os.unlink(save_out)
                else:
                    raise FileExistsError(
                        f"File exists and is not a symlink: {save_out}"
                    )
            save_out.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(save_file.resolve(), save_out.resolve())

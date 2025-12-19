import pathlib as pl
import shutil as sh

save_dir = pl.Path("../../subbasins/transfer/saves")
dir_out = pl.Path("saves")

correct_features = [
    "routing_area_count_agg",
    "routing_waterbody_type_agg",
    "routing_waterbody_area_agg",
    "routing_waterbody_capacity_agg",
    "routing_waterbody_fraction_agg",
    "routing_area_sum_agg",
]

csv_files = save_dir.rglob("*.csv")
csv_files = sorted(csv_files)

csv_file = csv_files[0]
for csv_file in csv_files:
    csv_relative = csv_file.relative_to(save_dir)

    if "_flux" in csv_relative.stem or "_mean" in csv_relative.stem:
        continue
    continue_loop = False
    for feature in correct_features:
        if feature in csv_relative.stem:
            continue_loop = True
            break
    if continue_loop:
        continue

    print(f"csv_relative: {csv_relative}")

    out_file = dir_out / csv_relative
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.is_symlink():
        out_file.unlink()
    if out_file.exists():
        continue
    sh.copyfile(csv_file, out_file)

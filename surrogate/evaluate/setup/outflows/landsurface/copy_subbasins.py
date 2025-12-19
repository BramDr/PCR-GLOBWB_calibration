import pathlib as pl
import shutil as sh

save_dir = pl.Path("../../subbasins/landsurface/saves")
dir_out = pl.Path("saves")

csv_files = save_dir.rglob("*.csv")
csv_files = sorted(csv_files)

csv_file = csv_files[0]
for csv_file in csv_files:
    csv_relative = csv_file.relative_to(save_dir)
    print(f"csv_relative: {csv_relative}")

    out_file = dir_out / csv_relative
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.is_symlink():
        out_file.unlink()
    if out_file.exists():
        continue
    sh.copyfile(csv_file, out_file)

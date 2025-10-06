import pathlib as pl
import os

save_dir = pl.Path("saves")

save_files = save_dir.rglob("*")
save_files = [f for f in save_files if f.is_symlink()]
for save_file in save_files:
    save_file.unlink()

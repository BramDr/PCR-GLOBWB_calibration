import pathlib as pl
import os

input_dir = pl.Path("../../transfer/saves")
out_dir = pl.Path("saves")

if out_dir.is_symlink():
    os.unlink(out_dir)
out_dir.parent.mkdir(parents=True, exist_ok=True)
os.symlink(input_dir.resolve(), out_dir.resolve())

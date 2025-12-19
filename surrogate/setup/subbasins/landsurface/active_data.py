import pathlib as pl

from setup.utils.active_data import active_data

input_dir = pl.Path("../../input/landsurface")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

active_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    dataset="input",
)

active_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    dataset="output",
)

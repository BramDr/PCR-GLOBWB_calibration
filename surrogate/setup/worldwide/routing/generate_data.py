import pathlib as pl

from setup.utils.generate_data import generate_data

input_dir = pl.Path("../../input/routing")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

generate_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    patterns=[pl.Path("functions/")],
    dataset="input",
)

generate_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    patterns=[pl.Path("functions/")],
    dataset="output",
)

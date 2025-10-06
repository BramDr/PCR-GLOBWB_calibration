import pathlib as pl

from setup.utils.anomaly_data import anomaly_data

input_dir = pl.Path("../../input/landsurface")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

anomaly_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    patterns=[pl.Path("functions/")],
    dataset="input",
)

anomaly_data(
    save_dir=save_dir,
    input_dir=input_dir,
    out_dir=out_dir,
    patterns=[pl.Path("functions/")],
    dataset="output",
)

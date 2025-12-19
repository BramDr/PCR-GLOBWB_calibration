import pathlib as pl

from evaluate.utils.transform_spatial_to_map import transform_spatial_to_map

save_dir = pl.Path("saves_world")
out_dir = pl.Path("saves_world")

transform_spatial_to_map(
    data_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
    resolution=5 / 60,  # 5 arc-minutes
)

transform_spatial_to_map(
    data_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
    resolution=5 / 60,  # 5 arc-minutes
)

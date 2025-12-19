import pathlib as pl

from evaluate.utils.plot_performance import plot_performance

save_dir = pl.Path("saves/test")
out_dir = pl.Path("saves")

plot_performance(
    save_dir=save_dir,
    out_dir=out_dir,
)

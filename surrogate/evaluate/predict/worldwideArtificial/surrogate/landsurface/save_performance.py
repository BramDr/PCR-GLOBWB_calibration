import pathlib as pl

from evaluate.utils.save_performance import save_performance

setup_dir = pl.Path(
    "../../../../../setup/worldwideArtificial/landsurface/saves/test"
)
predict_dir = pl.Path(
    "../../../../../predict/worldwideArtificial/surrogate/landsurface/saves/test"
)
out_dir = pl.Path("saves/test")

save_performance(
    data_dir=predict_dir,
    setup_dir=setup_dir,
    out_dir=out_dir,
    dataset="output",
)

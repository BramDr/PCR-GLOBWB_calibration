import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetTimeseries import SaveDatasetTimeseries
from evaluate.utils.SaveDatasetHistogram import SaveDatasetHistogram

setup_dir = pl.Path("../../../../setup/worldwideArtificial/landsurface/saves")
out_dir = pl.Path("saves")

histogram = SaveDatasetHistogram(out_dir=out_dir)
timeseries = SaveDatasetTimeseries(out_dir=out_dir)

save_dataset(
    data_dir=setup_dir,
    dataset="output",
    functions=[
        histogram,
        timeseries,
    ],
)

save_dataset(
    data_dir=setup_dir,
    dataset="input",
    functions=[
        histogram,
        timeseries,
    ],
)

import pathlib as pl

from evaluate.utils.save_dataset import save_dataset
from evaluate.utils.SaveDatasetTimeseries import SaveDatasetTimeseries
from evaluate.utils.SaveDatasetHistogram import SaveDatasetHistogram
from evaluate.utils.SaveDatasetSpatial import SaveDatasetSpatial

prepare_dir = pl.Path("../../../../../prepare/saves")
predict_dir = pl.Path(
    "../../../../../predict/subbasins/surrogate/landsurface/saves"
)
out_dir = pl.Path("saves")

histogram = SaveDatasetHistogram(out_dir=out_dir)
timeseries = SaveDatasetTimeseries(out_dir=out_dir)
spatial = SaveDatasetSpatial(
    prepare_dir=prepare_dir,
    out_dir=out_dir,
    statistics=["mean"],
    spinup=1024,
)

save_dataset(
    data_dir=predict_dir,
    dataset="output",
    functions=[
        histogram,
        timeseries,
        spatial,
    ],
)

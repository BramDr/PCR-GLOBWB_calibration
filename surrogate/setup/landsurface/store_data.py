import pathlib as pl
import datetime as dt

from setup.utils.store_model_data import store_model_data

configuration_file = pl.Path(
    "../../../PCR-GLOBWB/configuration/05min_artificial.ini"
)
prepare_dir = pl.Path("../../prepare")
base_dir = pl.Path("../input")
input_dir = pl.Path("../input/landsurface")
out_dir = pl.Path("saves")
start = dt.date(2000, 1, 1)
end = dt.date(2010, 12, 31)
temporal_fractions = {"train": 2 / 3, "validate": 2 / 3, "test": 1}

prepare_base_dir = prepare_dir / "saves"
prepare_save_dir = prepare_dir / "landsurface" / "saves"

store_model_data(
    base_dir=base_dir,
    input_dir=input_dir,
    prepare_base_dir=prepare_base_dir,
    prepare_save_dir=prepare_save_dir,
    out_dir=out_dir,
    start=start,
    end=end,
    dataset="input",
    temporal_fractions=temporal_fractions,
    configuration_file=configuration_file,
    verbose=2,
)

store_model_data(
    base_dir=base_dir,
    input_dir=input_dir,
    prepare_base_dir=prepare_base_dir,
    prepare_save_dir=prepare_save_dir,
    out_dir=out_dir,
    start=start,
    end=end,
    dataset="output",
    temporal_fractions=temporal_fractions,
    configuration_file=configuration_file,
    verbose=2,
)

import pathlib as pl

from setup.utils.correct_data import correct_data

prepare_dir = pl.Path("../../../prepare/subbasins/saves")
save_dir = pl.Path("../../subbasins/routing/saves")
out_dir = pl.Path("saves")

fixed_features = {
    "routing_area_count_agg": 0,
    "routing_waterbody_type_agg": 0,
    "routing_waterbody_area_agg": 0,
    "routing_waterbody_capacity_agg": 0,
    "routing_waterbody_fraction_agg": 0,
}
replace_features = {
    "routing_area_sum_agg": "routing_area_agg",
}

correct_data(
    prepare_dir=prepare_dir,
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
    fixed_features=fixed_features,
    replace_features=replace_features,
)

correct_data(
    prepare_dir=prepare_dir,
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
)

import pathlib as pl

from setup.utils.backup_data import backup_data

save_dir = pl.Path("saves")
out_dir = pl.Path("backup")

area_feature = "routing_area_sum_agg"
fixed_features = {
    "routing_area_count_agg": 0,
    "routing_waterbody_type_agg": 0,
    "routing_waterbody_area_agg": 0,
    "routing_waterbody_capacity_agg": 0,
    "routing_waterbody_fraction_agg": 0,
}
replace_features = {
    "routing_area_agg": "routing_area_agg",
    "routing_area_sum_agg": "routing_area_agg",
}

backup_data(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="input",
    additional_features=[area_feature]
    + list(fixed_features.keys())
    + list(replace_features.keys()),
)

backup_data(
    save_dir=save_dir,
    out_dir=out_dir,
    dataset="output",
)

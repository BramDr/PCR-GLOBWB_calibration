from typing import Optional, Sequence
import pathlib as pl

import pandas as pd
import numpy as np

from .SubsetMetadata import SubsetMetadata
from .get_nc_coordinates_dates import get_nc_coordinates_dates
from .get_nc_array import get_nc_array
from .convert_aggregate import handle_conversion_aggregation


def store_pcrglobwb_data(
    features_df: pd.DataFrame,
    output_prefix: pl.Path,
    subset_metas: Sequence[SubsetMetadata],
    waterbody_ids_file: Optional[pl.Path] = None,
    area_file: Optional[pl.Path] = None,
    force_output: bool = False,
    verbose: int = 1,
) -> None:

    features = features_df["feature"].to_list()
    options = features_df["option"].to_list()

    variables = ["" for _ in features]
    if "variable" in features_df.columns:
        variables = features_df["variable"].to_list()
    aggregations = ["" for _ in features]
    if "aggregation" in features_df.columns:
        aggregations = features_df["aggregation"].to_list()
    conversions = ["" for _ in features]
    if "conversion" in features_df.columns:
        conversions = features_df["conversion"].to_list()

    for feature, option, variable, aggregation, conversion in zip(
        features, options, variables, aggregations, conversions
    ):
        if verbose > 0:
            print(f"working on {feature} ({option})")

        if (
            aggregation != "" and aggregation != "none"
        ) and waterbody_ids_file is None:
            raise ValueError(
                f"> aggregation is {aggregation} but waterbody_ids_file is None"
            )
        if (conversion != "" and conversion != "none") and area_file is None:
            raise ValueError(
                f"> conversion is {conversion} but area_file is None"
            )

        # Get option value
        value = output_prefix / f"{option}_dailyTot_output.nc"

        # Get feature subset outputs
        for subset_meta in subset_metas:
            subset_meta.acquire_outputs(feature=feature)
            if force_output:
                subset_meta.exists = False

        # Check if we can skip this feature
        all_exists = True
        for subset_meta in subset_metas:
            if not subset_meta.exists:
                all_exists = False
                break
        if all_exists:
            print("> all subsets already exist")
            continue

        # Get coordinates and dates
        if verbose > 1:
            print(f"aquiring coordinates and dates")
        value_lons, value_lats, value_datetimes = get_nc_coordinates_dates(
            file=value
        )
        if value_datetimes is not None:
            value_dates = np.array(
                [datetime.date() for datetime in value_datetimes]
            )
            value_dates = np.unique(value_dates)

        # Get coordinate subset indices
        for subset_index, subset_meta in enumerate(subset_metas):
            if verbose > 2:
                print(f"processing subset {subset_index}")
            if subset_meta.exists:
                continue
            subset_meta.calculate_spatial_indices(
                value_lons=value_lons,
                value_lats=value_lats,
            )
            subset_meta.calculate_temporal_indices(value_dates=value_dates)

        # Setup subset arrays
        d_indices = []
        for subset_meta in subset_metas:
            if subset_meta.exists:
                continue
            d_indices.append(subset_meta.d_indices)
        d_indices = np.concatenate(d_indices, axis=0)
        d_indices = np.unique(d_indices)

        for subset_meta in subset_metas:
            subset_meta.setup_arrays(d_len=len(d_indices))

        # Loop all subset dates
        if verbose > 1:
            print(f"looping dates")
        for d_index in d_indices:
            date_index = None
            if value_dates is not None:
                date_index = d_index

            if verbose > 3:
                print(f"processing date {date_index}")

            # Retrive the data array
            value_array, variable = get_nc_array(
                file=value, variable_name=variable, date_index=date_index
            )

            # Handle conversion and aggregtation
            value_array, expanded = handle_conversion_aggregation(
                values=value_array,
                conversion=conversion,
                area_file=area_file,
                aggregate=aggregation,
                aggregate_ids_file=waterbody_ids_file,
            )
            if expanded:
                for subset_meta in subset_metas:
                    if subset_meta.exists:
                        continue
                    subset_meta.expand_spatial_indices(
                        nrows=value_array.shape[0],
                        ncols=value_array.shape[1],
                    )

            # Store subset data (only if date is needed)
            for subset_index, subset_meta in enumerate(subset_metas):
                if verbose > 4:
                    print(f"processing subset {subset_index}")
                if subset_meta.exists:
                    continue
                if d_index not in subset_meta.d_indices:
                    continue
                time_index = np.where(d_indices == d_index)[0][0]
                subset_meta.set_array(array=value_array, index=time_index)

        # Store
        if verbose > 1:
            print(f"storing subsets")
        for subset_index, subset_meta in enumerate(subset_metas):
            if verbose > 2:
                print(f"processing subset {subset_index}")
            if subset_meta.exists:
                continue
            subset_meta.store()

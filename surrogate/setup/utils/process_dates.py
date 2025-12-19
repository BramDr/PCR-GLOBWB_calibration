from typing import Optional
import datetime as dt

import numpy as np

from .search_sorted import (
    sort_flip,
    unflip_indices,
    calculate_searchsorted_indices,
)
from .calculate_indices_mapping import calculate_indices_mapping
from .calculate_date_indices import calculate_date_indices


def process_dates(
    dates: np.ndarray, array_dates: Optional[np.ndarray] = None  # dt.date
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, Optional[np.ndarray]]:

    # Flip dates if they are not sorted so we can use np.searchsorted
    dates_flipped = False
    if array_dates is not None:
        # Convert dates to date values so we can use is_sorted
        array_dates = np.array([date.toordinal() for date in array_dates])
        array_dates, dates_flipped = sort_flip(array=array_dates)
        # Convert date values to dates so we can continue
        array_dates = np.array(
            [dt.date.fromordinal(date) for date in array_dates]
        )

    # Find the indices of the unique dates
    udates = np.unique(dates)
    udate_indices = np.zeros(shape=(udates.size,), dtype=np.int64)
    frequency = "single-year_yearly"
    if array_dates is not None and array_dates.size > 1:
        udate_indices, frequency = calculate_date_indices(
            to_date=udates, from_date=array_dates
        )

    # Unflip dates, and their indices, if they were flipped
    if dates_flipped:
        udate_indices, array_dates = unflip_indices(
            indices=udate_indices, array=array_dates
        )

    # Map the unqiue indices to the dates
    # Convert dates to date values so we can use np.searchsorted
    dates = np.array([date.toordinal() for date in dates])
    udates = np.array([date.toordinal() for date in udates])
    date_uindices = calculate_searchsorted_indices(
        to_array=dates, from_array=udates
    )
    # Convert date values to dates so we can continue
    dates = np.array([dt.date.fromordinal(date) for date in dates])
    udates = np.array([dt.date.fromordinal(date) for date in udates])
    full_indices = udate_indices[date_uindices]

    # Calculate the dates mapping
    indices, mapping = calculate_indices_mapping(indices=full_indices)

    # Store the original dates
    original_dates = None
    if array_dates is not None:
        original_dates = array_dates[indices]

    return full_indices, indices, mapping, frequency, original_dates

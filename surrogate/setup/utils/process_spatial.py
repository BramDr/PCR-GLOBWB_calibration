from typing import Sequence, Optional

import numpy as np

from .search_sorted import (
    sort_flip,
    unflip_indices,
    calculate_searchsorted_indices,
)
from .calculate_indices_mapping import calculate_indices_mapping


def process_spatial(
    lons: Sequence[float],
    lats: Sequence[float],
    array_lons: Optional[np.ndarray] = None,
    array_lats: Optional[np.ndarray] = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
]:

    # Flip lons and lats if they are not sorted so we can use np.searchsorted
    lons_flipped = False
    lats_flipped = False
    if array_lons is not None:
        array_lons, lons_flipped = sort_flip(array=array_lons)
    if array_lats is not None:
        array_lats, lats_flipped = sort_flip(array=array_lats)

    # Find the indices of the unique lons and lats
    ulons = np.unique(lons)
    ulats = np.unique(lats)
    ulon_indices = np.zeros(shape=(ulons.size,), dtype=np.int64)
    ulat_indices = np.zeros(shape=(ulats.size,), dtype=np.int64)
    if array_lons is not None and array_lats is not None:
        ulon_indices = calculate_searchsorted_indices(
            from_array=array_lons, to_array=ulons
        )
        ulat_indices = calculate_searchsorted_indices(
            from_array=array_lats, to_array=ulats
        )

    # Unflip lons and lats, and their indices, if they were flipped
    if lons_flipped:
        ulon_indices, array_lons = unflip_indices(
            indices=ulon_indices, array=array_lons
        )
    if lats_flipped:
        ulat_indices, array_lats = unflip_indices(
            indices=ulat_indices, array=array_lats
        )

    # Map the unqiue indices to the lons and lats
    lon_uindices = calculate_searchsorted_indices(
        to_array=lons, from_array=ulons
    )
    lat_uindices = calculate_searchsorted_indices(
        to_array=lats, from_array=ulats
    )
    full_lon_indices = ulon_indices[lon_uindices]
    full_lat_indices = ulat_indices[lat_uindices]

    # Calculate the combined lon/lat indices and mapping
    lons_size = 0
    if array_lons is not None:
        lons_size = array_lons.size
    full_indices = full_lon_indices + full_lat_indices * lons_size

    indices, mapping = calculate_indices_mapping(indices=full_indices)

    # Store the original lons and lats
    original_lons = None
    original_lats = None
    if array_lats is not None and array_lons is not None:
        original_lon_indices = indices % lons_size
        original_lat_indices = indices // lons_size
        original_lons = array_lons[original_lon_indices]
        original_lats = array_lats[original_lat_indices]

    return full_indices, indices, mapping, original_lons, original_lats

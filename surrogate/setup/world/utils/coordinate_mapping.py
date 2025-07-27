import numpy as np


def calculate_coordinate_mapping(
    from_coordinates: np.ndarray, to_ucoordinates: np.ndarray
) -> np.ndarray:

    from_ucoordinates, reverse_indices = np.unique(
        from_coordinates, return_inverse=True
    )

    indices = []
    for ucoordinate in from_ucoordinates:
        diff = np.abs(to_ucoordinates - ucoordinate)
        index = np.argmin(diff)
        indices.append(index)

    indices = np.array(indices)
    indices = indices[reverse_indices]
    return indices

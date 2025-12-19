from typing import Optional
import pathlib as pl

import numpy as np
import netCDF4 as nc


def get_nc_array(
    file: pl.Path,
    variable_name: str | None = None,
    date_index: Optional[int] = None,
) -> tuple[np.ndarray, str]:

    values, variable_name = get_nc_array_spatial(
        file=file, variable_name=variable_name, date_index=date_index
    )
    return values, variable_name


def get_nc_array_spatial(
    file: pl.Path,
    variable_name: str | None = None,
    date_index: Optional[int] = None,
) -> tuple[np.ndarray, str]:

    dataset = nc.Dataset(file)
    if (
        variable_name == ""
        or variable_name.lower() == "none"
        or variable_name is None
    ):
        variable_names = [
            name
            for name in dataset.variables.keys()
            if name.lower()
            not in ["lat", "lon", "time", "latitude", "longitude"]
        ]

        variable_name = variable_names[0]

        if len(variable_names) > 1:
            # Gather dimension names
            lat_name = [
                name
                for name in dataset.variables.keys()
                if name.lower() in ["lat", "latitude"]
            ][0]
            lon_name = [
                name
                for name in dataset.variables.keys()
                if name.lower() in ["lon", "longitude"]
            ][0]
            time_name = [
                name
                for name in dataset.variables.keys()
                if name.lower() in ["time"]
            ]
            if len(time_name) == 0:
                time_name = None
            else:
                time_name = time_name[0]

            # Find variable name that includes lat, lon, and (optional) time dimensions
            variable_name = None
            for name in variable_names:
                if lat_name not in dataset.variables[name].dimensions:
                    continue
                if lon_name not in dataset.variables[name].dimensions:
                    continue
                if time_name is not None:
                    if time_name not in dataset.variables[name].dimensions:
                        continue
                variable_name = name
                break
            if variable_name is None:
                raise ValueError(
                    f"Could not find a variable with lat, lon, and time dimensions"
                )

    if date_index is None:
        values = dataset.variables[variable_name][...]
    else:
        values = dataset.variables[variable_name][date_index, ...]
    dataset.close()

    if np.issubdtype(values.dtype, np.integer):
        values = values.filled(fill_value=-1)
    elif np.issubdtype(values.dtype, np.floating):
        values = values.filled(fill_value=np.nan)
    else:
        raise ValueError(f"data type not recognized: {values.dtype}")

    return values, variable_name

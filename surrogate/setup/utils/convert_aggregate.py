from typing import Optional
import pathlib as pl

import pcraster as pcr
import numpy as np

from .regrid_array_uniform import regrid_array_uniform


def handle_conversion_aggregation(
    values: np.ndarray,
    conversion: str = "",
    area_file: Optional[pl.Path] = None,
    aggregate: str = "",
    aggregate_ids_file: Optional[pl.Path] = None,
) -> None:

    if conversion == "" and aggregate == "":
        return values
    if conversion != "" and area_file is None:
        raise ValueError(f"conversion {conversion} requires area")
    if aggregate != "" and aggregate_ids_file is None:
        raise ValueError(f"aggregation {aggregate} requires aggregate_ids")

    area = None
    if area_file is not None:
        pcr.setclone(str(area_file))
        area = pcr.readmap(str(area_file))
        area = pcr.cover(area, 0)

    aggregate_ids = None
    if aggregate_ids_file is not None:
        pcr.setclone(str(aggregate_ids_file))
        aggregate_ids = pcr.readmap(str(aggregate_ids_file))
        aggregate_ids = pcr.cover(aggregate_ids, 0)

    ncols, nrows = pcr.clone().nrCols(), pcr.clone().nrRows()

    factor = 1
    if values.shape != (nrows, ncols):
        factor = int(nrows / values.shape[0])

    if factor != 1 and conversion != "":
        print(
            "Clone shape is {},{} while values shape is {}".format(
                nrows, ncols, values.shape
            )
        )
        raise ValueError("Cannot disaggregate and convert at the same time")

    values = regrid_array_uniform(
        array=values, factor=factor, aggregation_type="disaggregate"
    )

    values_map = pcr.numpy2pcr(pcr.Scalar, values, np.nan)

    if conversion != "":
        values_map = convert_array(
            array_map=values_map, conversion=conversion, area=area
        )

    if aggregate != "":
        values_map = aggregate_array(
            array_map=values_map, aggregate=aggregate, ids=aggregate_ids
        )

    values = pcr.pcr2numpy(values_map, np.nan)

    values = regrid_array_uniform(
        array=values, factor=factor, aggregation_type="aggregate"
    )

    return values


def aggregate_array(
    array_map: pcr.Field, aggregate: str, ids: pcr.Field
) -> pcr.Field:

    if aggregate == "none" or aggregate == "":
        return array_map

    if aggregate == "mean" or aggregate == "average":
        array_map = pcr.ifthenelse(
            ids != 0, pcr.areaaverage(array_map, ids), array_map
        )
    elif aggregate == "sum" or aggregate == "total":
        array_map = pcr.ifthenelse(
            ids != 0, pcr.areatotal(array_map, ids), array_map
        )
    elif aggregate == "min" or aggregate == "minimum":
        array_map = pcr.ifthenelse(
            ids != 0, pcr.areaminimum(array_map, ids), array_map
        )
    elif aggregate == "max" or aggregate == "maximum":
        array_map = pcr.ifthenelse(
            ids != 0, pcr.areamaximum(array_map, ids), array_map
        )
    elif aggregate == "count":
        array_map = pcr.ifthenelse(
            ids != 0, pcr.areatotal(pcr.scalar(pcr.defined(array_map)), ids), 0
        )
    else:
        raise ValueError("Aggregation {} unknown".format(aggregate))

    return array_map


def convert_array(
    array_map: pcr.Field, conversion: str, area: pcr.Field
) -> pcr.Field:

    if conversion == "none" or conversion == "":
        return array_map

    if conversion == "to_flux":
        array_map = array_map * (area / 86400)
    elif conversion == "from_flux":
        array_map = array_map * (86400 / area)
    else:
        raise ValueError("Conversion {} unknown".format(conversion))

    return array_map

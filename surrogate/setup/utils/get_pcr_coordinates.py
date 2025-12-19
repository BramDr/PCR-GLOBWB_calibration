import pathlib as pl

import numpy as np
import pcraster as pcr


def get_pcr_coordinates(file: pl.Path) -> tuple[np.ndarray, np.ndarray]:
    pcr.setclone(str(file))

    cellSize = pcr.clone().cellSize()
    nrRows = pcr.clone().nrRows()
    nrCols = pcr.clone().nrCols()
    west = pcr.clone().west()
    north = pcr.clone().north()

    cellSize = round(cellSize, 6)
    west = round(west)
    north = round(north)
    east = round(west + cellSize * nrCols)
    south = round(north - cellSize * nrRows)

    lons = np.linspace(
        start=west + cellSize / 2, stop=east - cellSize / 2, num=nrCols
    )
    lats = np.linspace(
        start=north - cellSize / 2, stop=south + cellSize / 2, num=nrRows
    )

    return lons, lats

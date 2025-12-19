import pathlib as pl

import numpy as np
import pcraster as pcr


def get_pcr_array(file: pl.Path) -> np.ndarray:

    values = get_pcr_array_spatial(file=file)
    return values


def get_pcr_array_spatial(file: pl.Path) -> np.ndarray:

    pcr.setclone(str(file))
    values = pcr.readmap(str(file))
    values = pcr.scalar(values)
    values = pcr.pcr2numpy(values, np.nan)
    return values

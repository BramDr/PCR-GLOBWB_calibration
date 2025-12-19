import pathlib as pl
import pcraster as pcr
import numpy as np
import xarray as xr

area_file = pl.Path('cellsize05min.correct.map')
ldd_file = pl.Path('lddsound_05min.map')
dir_out = pl.Path('.')

area = pcr.readmap(str(area_file))
ldd = pcr.readmap(str(ldd_file))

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

lons = np.linspace(start=west + cellSize / 2,
                   stop=east - cellSize / 2,
                   num=nrCols)
lats = np.linspace(start=north - cellSize / 2,
                   stop=south + cellSize / 2,
                   num=nrRows)

accumulation = pcr.catchmenttotal(area, ldd)
accumulation = pcr.pcr2numpy(accumulation, np.nan)
accumulation = accumulation * 1e-12  # Convert from m2 to Mm2

accumulation = xr.DataArray(
    accumulation,
    dims=['lat', 'lon'],
    coords={
        'lon': lons,
        'lat': lats
    },
    name='accumulation'
)
accumulation.attrs['units'] = 'Mm2'

accumulation.plot()

accumulation_out = dir_out / 'accumulation_05min.nc'
accumulation_out.parent.mkdir(parents=True, exist_ok=True)
accumulation.to_netcdf(accumulation_out)

import pathlib as pl
import numpy as np
import xarray as xr

asc_file = pl.Path('data/glim_wgs84_0point5deg.txt.asc')
nc_file = pl.Path('glim_wgs84_0point5deg.txt.nc')

with open(asc_file, 'r') as f:
    header_lines = []
    for i in range(6):
        line = f.readline()
        header_lines.append(line)

ncols = int(header_lines[0].split()[1])
nrows = int(header_lines[1].split()[1])
xllcorner = float(header_lines[2].split()[1])
yllcorner = float(header_lines[3].split()[1])
cellsize = float(header_lines[4].split()[1])
nodata_value = int(header_lines[5].split()[1])

lats = np.linspace(90 - cellsize / 2, -90 + cellsize / 2, nrows)
lons = np.linspace(-180 + cellsize / 2, 180 - cellsize / 2, ncols)

with open(asc_file, 'r') as f:
    for i in range(6):
        # Skip the header lines
        f.readline()
    data_lines = f.readlines()

array = np.full((nrows, ncols), nodata_value, dtype=np.int32)
for i, line in enumerate(data_lines):
    if i >= nrows:
        break
    values = list(map(int, line.split()))
    array[i, :] = values
array[array < 0] = nodata_value

dataarray = xr.DataArray(data=array,
                         dims=['lat', 'lon'],
                         coords={'lat': lats,
                                 'lon': lons},
                         name='lithology')
dataarray.to_netcdf(nc_file,
                    encoding={'lithology': {'dtype': 'int32',
                                            'missing_value': nodata_value,
                                            '_FillValue': nodata_value,
                                            'zlib': True,
                                            'complevel': 5}})

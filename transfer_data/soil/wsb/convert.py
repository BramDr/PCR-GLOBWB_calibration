import pathlib as pl

import numpy as np
import geopandas as gpd
import pandas as pd
from rasterio import features
from rasterio import transform
from rasterio.enums import MergeAlg
import xarray as xr

data_dir = pl.Path('data')
out_dir = pl.Path('.')

shape_files = data_dir.rglob('*.shp')
shape_files = sorted(shape_files)

# Define the transformation from the latlon coordinates to the raster coordinates
west = -180
east = 180
north = 90
south = -90
resolution = 30/3600  # 30 arc seconds in degrees
nrows = int((north - south) / resolution)
ncols = int((east - west) / resolution)
lats = np.linspace(north - resolution / 2,
                   south + resolution / 2,
                   nrows)
lons = np.linspace(west + resolution / 2,
                   east - resolution / 2,
                   ncols)
resolution_transform = transform.from_origin(west=west,
                                             north=north,
                                             xsize=resolution,
                                             ysize=resolution)

shape_file = shape_files[0]
for shape_file in shape_files:
    print(f'shape_file: {shape_file}')

    coverage_out = out_dir / f'{shape_file.stem}.nc'
    if coverage_out.exists():
        print(f'already exists')
        continue

    shape = gpd.read_file(shape_file)
    shape = shape.to_crs('EPSG:4326')

    # Rasterize the geometries
    geometries = [(g, 1) for g in shape["geometry"]]
    coverage = features.rasterize(geometries,
                                  out_shape=(nrows, ncols),
                                  transform=resolution_transform,
                                  fill=0,
                                  all_touched=True,
                                  merge_alg=MergeAlg.replace,
                                  dtype=np.float32)

    coverage = xr.DataArray(coverage,
                            dims=['lat', 'lon'],
                            coords={'lat': lats, 'lon': lons},
                            name=shape_file.stem,
                            attrs={'units': '-'})

    coverage_tmp = coverage_out.with_suffix('.tmp.nc')
    coverage_tmp.parent.mkdir(parents=True, exist_ok=True)
    coverage.to_netcdf(coverage_tmp,
                       encoding={shape_file.stem: {'zlib': True,
                                                   'complevel': 5}})
    coverage_tmp.rename(coverage_out)

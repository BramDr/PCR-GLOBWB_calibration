import pathlib as pl

import numpy as np
import fiona
import geopandas as gpd
from rasterio import features
from rasterio import transform
from rasterio.enums import MergeAlg
import xarray as xr

glhymps_file = pl.Path('data/GLHYMPS.gdb')

fiona.listlayers(glhymps_file)
glhymps = gpd.read_file(
    glhymps_file, layer='Final_GLHYMPS_Polygon')
glhymps = glhymps.to_crs('EPSG:4326')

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

# Rasterize the geometries
geometries = [(g, int(i)) for g, i in zip(glhymps["geometry"], glhymps.index)]
mapping = features.rasterize(geometries,
                             out_shape=(nrows, ncols),
                             transform=resolution_transform,
                             fill=-1,
                             all_touched=True,
                             merge_alg=MergeAlg.replace,
                             dtype=np.int64)
mask = mapping != -1

assert mask.sum() > 0, 'No data found in the rasterized mapping'

# Porosity
porosity = np.full(shape=mapping.shape,
                   fill_value=np.nan,
                   dtype=np.float32)
porosity[mask] = glhymps.loc[mapping[mask], 'Porosity'].values
porosity[porosity < 0] = np.nan
porosity[porosity > 1] = np.nan
porosity = xr.DataArray(porosity,
                        dims=['lat', 'lon'],
                        coords={'lat': lats, 'lon': lons},
                        name='porosity',
                        attrs={'units': 'm m-1'})

porosity_out = pl.Path('glhymps_porosity_30sec_global.nc')
porosity_tmp = porosity_out.with_suffix('.tmp.nc')
porosity_tmp.parent.mkdir(parents=True, exist_ok=True)
porosity.to_netcdf(porosity_tmp,
                   encoding={'porosity': {'dtype': 'float32',
                                          'zlib': True,
                                          'complevel': 5}})
porosity_tmp.rename(porosity_out)
del porosity

# Permeability
permeability = np.full(shape=mapping.shape,
                       fill_value=np.nan,
                       dtype=np.float32)
permeability[mask] = glhymps.loc[mapping[mask],
                                 'Permeability_permafrost'].values
permeability[permeability > 0] = np.nan
permeability = xr.DataArray(permeability,
                            dims=['lat', 'lon'],
                            coords={'lat': lats, 'lon': lons},
                            name='log-permeability',
                            attrs={'units': 'log[m2]'})

permeability_out = pl.Path('glhymps_log-permeability_30sec_global.nc')
permeability_tmp = permeability_out.with_suffix('.tmp.nc')
permeability_tmp.parent.mkdir(parents=True, exist_ok=True)
permeability.to_netcdf(permeability_tmp,
                       encoding={'log-permeability': {'dtype': 'float32',
                                                      'zlib': True,
                                                      'complevel': 5}})
permeability_tmp.rename(permeability_out)

permeability = 10 ** permeability
permeability.name = 'permeability'
permeability.attrs['units'] = 'm2'

permeability_out = pl.Path('glhymps_permeability_30sec_global.nc')
permeability_tmp = permeability_out.with_suffix('.tmp.nc')
permeability_tmp.parent.mkdir(parents=True, exist_ok=True)
permeability.to_netcdf(permeability_tmp,
                       encoding={'permeability': {'dtype': 'float32',
                                                  'zlib': True,
                                                  'complevel': 5}})
permeability_tmp.rename(permeability_out)
del permeability

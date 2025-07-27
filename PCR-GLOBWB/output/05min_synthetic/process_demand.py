import pathlib as pl
import shutil
import sys

import pcraster as pcr
import numba as nb
import numpy as np
import xarray as xr

selected_domain = None
if len(sys.argv) > 1:
    selected_domain = sys.argv[1]


@nb.njit
def _interpolate_nearest(array: np.ndarray,
                         array_shape: tuple,
                         reference_shape: tuple) -> np.ndarray:
    factor = reference_shape[0] // array_shape[0]
    interp_array = np.full((reference_shape[0], reference_shape[1]), np.nan)
    for i in range(array_shape[0]):
        for j in range(array_shape[1]):
            interp_array[i*factor:(i+1)*factor, j *
                         factor:(j+1)*factor] = array[i, j]
    return interp_array


def interpolate_nearest(dataarray: xr.DataArray,
                        reference: xr.DataArray) -> xr.DataArray:
    array = dataarray.values
    interp_array = _interpolate_nearest(array, array.shape, reference.shape)
    interp_dataarray = xr.DataArray(interp_array,
                                    coords=reference.coords,
                                    dims=reference.dims)
    return interp_dataarray


def extrapolate_efficiency(efficiency: xr.DataArray,
                           area: xr.DataArray) -> xr.DataArray:
    prev_nrRows = pcr.clone().nrRows()
    prev_nrCols = pcr.clone().nrCols()
    prev_cellSize = round(pcr.clone().cellSize(), 3)
    prev_west = round(pcr.clone().west(), 3)
    prev_north = round(pcr.clone().north(), 3)

    nrRows = area.lat.size
    nrCols = area.lon.size
    cellSize = round(area.lon.values[1] - area.lon.values[0], 3)
    west = round(area.lon.values[0] - cellSize / 2, 3)
    north = round(area.lat.values[0] + cellSize / 2, 3)
    pcr.setclone(nrRows, nrCols, cellSize, west, north)

    efficiency_map = pcr.numpy2pcr(pcr.Scalar, efficiency.values, np.nan)
    window_size = 1.25 * pcr.clone().cellSize()
    window_size = min(window_size,
                      min(pcr.clone().nrRows(),
                          pcr.clone().nrCols()) * pcr.clone().cellSize())
    try:
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, window_size))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, window_size))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, window_size))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, window_size))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, window_size))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, 0.75))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, 1.00))
        efficiency_map = pcr.cover(efficiency_map,
                                   pcr.windowaverage(efficiency_map, 1.50))
    except:
        pass
    efficiency_map = pcr.cover(efficiency_map, 1.0)
    efficiency_map = pcr.max(0.1, efficiency_map)
    efficiency_values = pcr.pcr2numpy(efficiency_map, np.nan)
    efficiency = xr.DataArray(efficiency_values,
                              coords=area.coords,
                              dims=area.dims)

    pcr.setclone(prev_nrRows, prev_nrCols,
                 prev_cellSize, prev_west, prev_north)

    return efficiency


parameters_dir = pl.Path('../../parameters/global_05min_release')
parameters_dir_30min = pl.Path('../../parameters/global_30min_release')
simulation_dir = pl.Path('domains')

area_dir = parameters_dir / 'routing' / 'ldd_and_cell_area'
area_file = area_dir / 'cellsize05min.correct.map'
pcr.setclone(str(area_file))
area = pcr.readmap(str(area_file))
area = pcr.pcr2numpy(area, np.nan)

cellSize = pcr.clone().cellSize()
nrRows = pcr.clone().nrRows()
nrCols = pcr.clone().nrCols()
west = pcr.clone().west()
north = pcr.clone().north()
cellSize = round(cellSize, 4)
west = round(west)
north = round(north)
east = round(west + cellSize * nrCols)
south = round(north - cellSize * nrRows)

global_lons = np.linspace(west + cellSize / 2, east - + cellSize / 2, nrCols)
global_lats = np.linspace(north - cellSize / 2, south + cellSize / 2, nrRows)

area = xr.DataArray(area,
                    coords=[('lat', global_lats),
                            ('lon', global_lons)])

irrigation_area_dir = parameters_dir / \
    'waterUse' / 'irrigation' / 'irrigated_areas'
irrigation_area_file = irrigation_area_dir / 'irrigationArea05ArcMin.nc'
with xr.open_dataarray(irrigation_area_file) as irrigation_area:
    pass

paddy_fraction_dir = parameters_dir / \
    'landSurface' / 'landCover' / 'irrPaddy'
paddy_fraction_file = paddy_fraction_dir / 'fractionPaddy.nc'
with xr.open_dataarray(paddy_fraction_file) as paddy_fraction:
    pass

nonpaddy_fraction_dir = parameters_dir / \
    'landSurface' / 'landCover' / 'irrNonPaddy'
nonpaddy_fraction_file = nonpaddy_fraction_dir / 'fractionNonPaddy.nc'
with xr.open_dataarray(nonpaddy_fraction_file) as nonpaddy_fraction:
    pass

paddy_coefficient_dir = parameters_dir_30min / \
    'landSurface' / 'landCover' / 'irrPaddy'
paddy_coefficient_file = paddy_coefficient_dir / \
    'Global_CropCoefficientKc-IrrPaddy_30min.nc'
with xr.open_dataarray(paddy_coefficient_file) as paddy_coefficient:
    pass

nonpaddy_coefficient_dir = parameters_dir_30min / \
    'landSurface' / 'landCover' / 'irrNonPaddy'
nonpaddy_coefficient_file = nonpaddy_coefficient_dir / \
    'Global_CropCoefficientKc-IrrNonPaddy_30min.nc'
with xr.open_dataarray(nonpaddy_coefficient_file) as nonpaddy_coefficient:
    pass

efficiency_dir = parameters_dir_30min / \
    'waterUse' / 'irrigation' / 'irrigation_efficiency'
efficiency_file = efficiency_dir / 'efficiency.nc'
with xr.open_dataarray(efficiency_file) as efficiency:
    pass

# Loop over domains
domains = [d.stem for d in simulation_dir.iterdir() if d.is_dir()]
domains = sorted(domains)

if selected_domain is not None:
    assert selected_domain in domains, \
        f'Selected domain {selected_domain} not in {domains}'

domain = domains[0]
for domain in domains:
    if selected_domain is not None:
        if domain != selected_domain:
            continue
    print(f'domain: {domain}')

    simulation_domain_dir = simulation_dir / domain
    simulation_functions_dir = simulation_domain_dir / 'functions'
    functions = [d.stem for d in simulation_functions_dir.iterdir()
                 if d.is_dir()]

    function = functions[0]
    for function in functions:
        print(f'function: {function}')

        simulation_function_dir = simulation_functions_dir / function

        demand_out = simulation_function_dir / 'netcdf' / \
            f'irrigationDemand_dailyTot_output.nc'
        if demand_out.exists():
            print(f'demand_out exist: {demand_out}')
            continue

        reference_file = simulation_function_dir / \
            'netcdf' / 'referencePotET_dailyTot_output.nc'
        with xr.open_dataarray(reference_file) as reference:
            pass

        evaporation_file = simulation_function_dir / 'netcdf' / \
            'evaporation_from_irrigation_dailyTot_output.nc'
        with xr.open_dataarray(evaporation_file) as evaporation:
            pass

        paddy_withdrawal_file = simulation_function_dir / 'netcdf' / \
            'irrPaddyWaterWithdrawal_dailyTot_output.nc'
        with xr.open_dataarray(paddy_withdrawal_file) as paddy_withdrawal:
            pass

        nonpaddy_withdrawal_file = simulation_function_dir / 'netcdf' / \
            'irrNonPaddyWaterWithdrawal_dailyTot_output.nc'
        with xr.open_dataarray(nonpaddy_withdrawal_file) as nonpaddy_withdrawal:
            pass

        withdrawal = paddy_withdrawal + nonpaddy_withdrawal

        lons = reference.lon.values
        lats = reference.lat.values
        years = reference.time.dt.year.values

        resolution = lons[1] - lons[0]
        lon_slice = slice(lons[0] - resolution / 2, lons[-1] + resolution / 2)
        lat_slice = slice(lats[0] + resolution / 2, lats[-1] - resolution / 2)

        domain_area = area.sel(lon=lon_slice, lat=lat_slice)
        domain_irrigation_area = irrigation_area.sel(
            lon=lon_slice, lat=lat_slice)

        lon_slice = slice(lons[0] - (6./60.) / 2, lons[-1] + (6./60.) / 2)
        lat_slice = slice(lats[0] + (6./60.) / 2, lats[-1] - (6./60.) / 2)
        domain_paddy_fraction = paddy_fraction.sel(
            lon=lon_slice, lat=lat_slice)
        domain_nonpaddy_fraction = nonpaddy_fraction.sel(
            lon=lon_slice, lat=lat_slice)

        # Calculate paddy and non-paddy irrigation fractions as done in PCR-GLOBWB
        domain_irr_fraction = domain_paddy_fraction + domain_nonpaddy_fraction.values
        domain_paddy_irr_fraction = xr.where(
            domain_irr_fraction > 0, domain_paddy_fraction / domain_irr_fraction.values, 0)
        domain_paddy_irr_fraction = domain_paddy_irr_fraction.clip(0, 1)
        domain_nonpaddy_irr_fraction = 1 - domain_paddy_irr_fraction

        lon_slice = slice(lons[0] - (30./60.) / 2, lons[-1] + (30./60.) / 2)
        lat_slice = slice(lats[0] + (30./60.) / 2, lats[-1] - (30./60.) / 2)
        domain_paddy_coefficient = paddy_coefficient.sel(
            lon=lon_slice, lat=lat_slice)
        domain_nonpaddy_coefficient = nonpaddy_coefficient.sel(
            lon=lon_slice, lat=lat_slice)
        domain_efficiency = efficiency.sel(lon=lon_slice, lat=lat_slice)

        # Extrapolate efficiency map as done in PCR-GLOBWB
        domain_efficiency = interpolate_nearest(domain_efficiency, domain_area)
        domain_efficiency = extrapolate_efficiency(
            domain_efficiency, domain_area)

        # Interpolate other
        domain_paddy_irr_fraction = interpolate_nearest(
            domain_paddy_irr_fraction, domain_area)
        domain_nonpaddy_irr_fraction = interpolate_nearest(
            domain_nonpaddy_irr_fraction, domain_area)

        year = years[0]
        for year in np.unique(years):
            print(f'year: {year}')

            year_demand_out = simulation_function_dir / 'netcdf' / 'demand' / \
                f'irrigationDemand_dailyTot_output_{year}.nc'
            if year_demand_out.exists():
                print(f'year_demand_out exist: {year_demand_out}')
                continue

            fyears = domain_irrigation_area.time.dt.year.values
            fyear = max(min(year, fyears[-1]), fyears[0])
            year_irrigation_area = domain_irrigation_area.sel(
                time=f'{fyear}-01-01')
            year_irrigation_area = year_irrigation_area * 10000.  # ha to m2
            year_irrigation_area = year_irrigation_area.clip(
                min=0, max=domain_area.values)

            # Calculate irrigation area fraction for paddy and non-paddy
            irrigation_area_fraction = year_irrigation_area / domain_area.values  # fraction
            year_nonpaddy_irr_fraction = irrigation_area_fraction * \
                domain_nonpaddy_irr_fraction.values  # fraction
            year_paddy_irr_fraction = irrigation_area_fraction * \
                domain_paddy_irr_fraction.values  # fraction

            year_demand = []

            dates = reference.isel(
                time=(reference.time.dt.year == year)).time.dt.date.values

            date = dates[0]
            for date in dates:

                date_actual = evaporation.sel(time=str(date))  # m
                date_withdrawal = withdrawal.sel(time=str(date))  # m
                date_reference = reference.sel(time=str(date))  # m

                fyear = domain_nonpaddy_coefficient.time.dt.year.values[0]
                date_nonpaddy_coefficient = domain_nonpaddy_coefficient.sel(
                    time=f'{fyear}-{date.month:02d}-{date.day:02d}')
                date_nonpaddy_coefficient = interpolate_nearest(
                    date_nonpaddy_coefficient, domain_area)
                date_nonpaddy_coefficient = date_nonpaddy_coefficient.fillna(0)
                date_nonpaddy_coefficient = date_nonpaddy_coefficient.clip(
                    min=0.2)

                fyear = domain_paddy_coefficient.time.dt.year.values[0]
                date_paddy_coefficient = domain_paddy_coefficient.sel(
                    time=f'{fyear}-{date.month:02d}-{date.day:02d}')
                date_paddy_coefficient = interpolate_nearest(
                    date_paddy_coefficient, domain_area)
                date_paddy_coefficient = date_paddy_coefficient.fillna(0)
                date_paddy_coefficient = date_paddy_coefficient.clip(min=0.2)

                # Calculate the potential irrigation area evaporation
                date_requirement = 0
                date_requirement += date_reference * date_nonpaddy_coefficient.values * \
                    year_nonpaddy_irr_fraction.values  # m
                date_requirement += date_reference * date_paddy_coefficient.values * \
                    year_paddy_irr_fraction.values  # m

                date_deficit = date_requirement - date_actual.values  # m
                date_deficit = date_deficit.clip(min=0)
                date_demand = date_withdrawal + date_deficit.values / domain_efficiency.values
                year_demand.append(date_demand)

            year_demand = xr.concat(year_demand, dim='time')
            year_demand.name = 'irrigation_demand'
            year_demand.attrs['units'] = 'm'
            year_demand.attrs['standard_name'] = 'irrigation_demand'
            year_demand.attrs['long_name'] = 'irrigation demand'

            encoding = {year_demand.name: {'zlib': True,
                                           'complevel': 4,
                                           'chunksizes': (1, year_demand.lat.size, year_demand.lon.size)}}

            year_demand_tmp = year_demand_out.with_suffix('.tmp.nc')
            year_demand_tmp.parent.mkdir(parents=True, exist_ok=True)
            year_demand.to_netcdf(year_demand_tmp,
                                  encoding=encoding)
            shutil.move(year_demand_tmp, year_demand_out)

        demand = []
        for year in np.unique(years):
            year_demand_out = simulation_function_dir / 'netcdf' / 'demand' / \
                f'irrigationDemand_dailyTot_output_{year}.nc'
            with xr.open_dataarray(year_demand_out) as year_demand:
                demand.append(year_demand)

        demand = xr.concat(demand, dim='time')
        demand.name = 'irrigation_demand'
        demand.attrs['units'] = 'm'
        demand.attrs['standard_name'] = 'irrigation_demand'
        demand.attrs['long_name'] = 'irrigation demand'

        encoding = {demand.name: {'zlib': True,
                                  'complevel': 4,
                                  'chunksizes': (1, demand.lat.size, demand.lon.size)}}

        demand_tmp = demand_out.with_suffix('.tmp.nc')
        demand_tmp.parent.mkdir(parents=True, exist_ok=True)
        demand.to_netcdf(demand_tmp,
                         encoding=encoding)
        shutil.move(demand_tmp, demand_out)

from typing import Optional
import pathlib as pl
import shutil
import sys

import pandas as pd
import numpy as np
import netCDF4 as nc

selected_domain = None
if len(sys.argv) > 1:
    selected_domain = sys.argv[1]


def aggregate_upstream_discharge(discharge_file: pl.Path,
                                 aggregated_file: pl.Path,
                                 cells: pd.DataFrame,
                                 ldd: pd.DataFrame,
                                 time_step: Optional[int] = None,
                                 verbose: int = 1) -> None:

    if verbose > 0:
        print(f'Adjusting {discharge_file}')

    waterbody_ids = pd.unique(
        ldd['waterbody_id'].loc[ldd['waterbody_id'] != 0])
    if waterbody_ids.size == 0:
        print('No waterbodies found')
        return

    with nc.Dataset(discharge_file) as dataset:
        times = dataset.variables['time'][:]

    if time_step is None:
        time_step = times.size

    for time_start in range(0, times.size, time_step):
        time_end = time_start + time_step
        if time_end > times.size:
            time_end = times.size

        if verbose > 1:
            print('Timesteps {}:{} (of {})'.format(time_start,
                                                   time_end,
                                                   times.size))

        with nc.Dataset(discharge_file) as dataset:
            variable = dataset.variables['discharge']
            discharge = variable[time_start:time_end, ...]

        with nc.Dataset(aggregated_file) as dataset:
            variable = dataset.variables['upstream_discharge']
            aggregated = variable[time_start:time_end, ...]

        waterbody_id = waterbody_ids[0]
        for i, waterbody_id in enumerate(waterbody_ids):
            if verbose > 2:
                print('Waterbody {} ({}/{})'.format(waterbody_id,
                                                    i,
                                                    waterbody_ids.size))

            waterbody_sel = ldd['waterbody_id'] == waterbody_id
            if waterbody_sel.sum() <= 1:
                continue

            waterbody_ldd = ldd.loc[waterbody_sel]
            waterbody_cells = cells.loc[waterbody_ldd.index]

            upstream_sel = np.logical_and(ldd['downstream_waterbody_id'] == waterbody_id,
                                          ldd['waterbody_transfer'])
            upstream_ldd = ldd.loc[upstream_sel]
            upstream_cells = cells.loc[upstream_ldd.index]

            waterbody_upstream = 0
            if upstream_ldd.index.size > 0:
                waterbody_upstream = np.sum(discharge[:,
                                                      upstream_cells['local_y'],
                                                      upstream_cells['local_x']],
                                            axis=-1,
                                            keepdims=True)

            aggregated[:,
                       waterbody_cells['local_y'],
                       waterbody_cells['local_x']] = waterbody_upstream

        with nc.Dataset(aggregated_file, mode='a') as dataset:
            variable = dataset.variables['upstream_discharge']
            variable[time_start: time_end, ...] = aggregated


prepare_dir = pl.Path('../../../surrogate/prepare/saves')
simulation_dir = pl.Path('domains')

ldd_file = prepare_dir / 'ldd.parquet'
ldd = pd.read_parquet(ldd_file)

cells_file = prepare_dir / 'cells.parquet'
cells = pd.read_parquet(cells_file)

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

    domain_cells = cells.loc[cells['domain'] == domain]
    domain_ldd = ldd.loc[domain_cells.index]

    simulation_domain_dir = simulation_dir / domain
    simulation_functions_dir = simulation_domain_dir / 'functions'
    functions = [d.stem for d in simulation_functions_dir.iterdir()
                 if d.is_dir()]

    function = functions[0]
    for function in functions:
        print(f'function: {function}')

        simulation_function_dir = simulation_functions_dir / function

        aggregated_out = simulation_function_dir / 'netcdf' / \
            'upstreamDischargeAgg_dailyTot_output.nc'
        if aggregated_out.exists():
            print(f'aggregated_out exists: {aggregated_out}')
            continue

        discharge_file = simulation_function_dir / \
            'netcdf' / 'discharge_dailyTot_output.nc'
        upstream_file = simulation_function_dir / \
            'netcdf' / 'upstreamDischarge_dailyTot_output.nc'

        aggregated_tmp = aggregated_out.with_suffix('.tmp.nc')
        shutil.copy(upstream_file, aggregated_tmp)

        aggregate_upstream_discharge(discharge_file=discharge_file,
                                     aggregated_file=aggregated_tmp,
                                     cells=domain_cells,
                                     ldd=domain_ldd,
                                     time_step=365,
                                     verbose=2)
        shutil.move(aggregated_tmp, aggregated_out)

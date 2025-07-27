from typing import Optional
import pathlib as pl
import shutil
import sys

import pandas as pd
import pcraster as pcr
import netCDF4 as nc

selected_domain = None
if len(sys.argv) > 1:
    selected_domain = sys.argv[1]


def upstream_output(discharge_file: pl.Path,
                    upstream_file: pl.Path,
                    cells: pd.DataFrame,
                    ldd: pd.DataFrame,
                    ldd_map: pcr.Field,
                    discharge_name: str,
                    upstream_name: str,
                    time_step: Optional[int] = None,
                    verbose: int = 1) -> None:

    if verbose > 0:
        print('Upstreaming {}'.format(discharge_file))

    outflow_sel = ldd['waterbody_outflow'].values
    out_sel = ldd['waterbody_out'].values
    wrong_sel = outflow_sel & ~out_sel
    wrong_ldd = ldd.loc[wrong_sel]
    wrong_x = cells.loc[wrong_ldd.index, 'local_x'].values
    wrong_y = cells.loc[wrong_ldd.index, 'local_y'].values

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
            variable = dataset.variables[discharge_name]
            discharge = variable[time_start:time_end, ...]

        with nc.Dataset(upstream_file) as dataset:
            variable = dataset.variables['upstream_discharge']
            upstream = variable[time_start:time_end, ...]

        discharge[:, wrong_y, wrong_x] = 0.0

        t = 0
        for t in range(discharge.shape[0]):

            discharge_t = discharge[t, ...]
            discharge_t = pcr.numpy2pcr(pcr.Scalar, discharge_t, 1e20)
            upstream_t = pcr.upstream(ldd_map, discharge_t)
            upstream_t = pcr.pcr2numpy(upstream_t, 1e20)
            upstream[t, ...] = upstream_t

        with nc.Dataset(upstream_file, mode='a') as dataset:
            variable = dataset.variables[upstream_name]
            variable[time_start:time_end, ...] = upstream


prepare_dir = pl.Path('../../../surrogate/prepare/saves')
save_dir = pl.Path('saves')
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

    save_domain_dir = save_dir / domain

    domain_cells = cells.loc[cells['domain'] == domain]
    domain_ldd = ldd.loc[domain_cells.index]

    ldd_file = save_domain_dir / 'ldd.map'
    pcr.setclone(str(ldd_file))
    ldd_map = pcr.readmap(str(ldd_file))

    simulation_domain_dir = simulation_dir / domain
    simulation_functions_dir = simulation_domain_dir / 'functions'
    functions = [d.stem for d in simulation_functions_dir.iterdir()
                 if d.is_dir()]

    function = functions[0]
    for function in functions:
        print(f'function: {function}')

        simulation_function_dir = simulation_functions_dir / function

        upstream_out = simulation_function_dir / \
            'netcdf' / 'upstreamDischarge_dailyTot_output.nc'
        if upstream_out.exists():
            print(f'upstream_out exists: {upstream_out}')
            continue

        discharge_file = simulation_function_dir / \
            'netcdf' / 'discharge_dailyTot_output.nc'

        upstream_tmp = upstream_out.with_suffix('.tmp.nc')
        shutil.copy(discharge_file, upstream_tmp)

        with nc.Dataset(upstream_tmp, mode='a') as ds:
            ds.renameVariable('discharge', 'upstream_discharge')
            variable = ds.variables['upstream_discharge']
            variable.standard_name = 'upstream_discharge'
            variable.long_name = 'upstream_discharge'

        upstream_output(discharge_file=discharge_file,
                        upstream_file=upstream_tmp,
                        cells=domain_cells,
                        ldd=domain_ldd,
                        ldd_map=ldd_map,
                        discharge_name='discharge',
                        upstream_name='upstream_discharge',
                        time_step=365,
                        verbose=2)
        shutil.move(upstream_tmp, upstream_out)

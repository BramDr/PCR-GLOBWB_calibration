import pathlib as pl

import numpy as np
import pcraster as pcr

parameters_dir = pl.Path('../../parameters/global_05min_release')
domain_dir = pl.Path('domains')
out_dir = pl.Path('saves')

ldd_dir = parameters_dir / 'routing' / 'ldd_and_cell_area'
ldd_file = ldd_dir / 'lddsound_05min.map'
pcr.setclone(str(ldd_file))
ldd = pcr.readmap(str(ldd_file))
ldd = pcr.pcr2numpy(ldd, 255)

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

domains = [d.stem for d in domain_dir.iterdir() if d.is_dir()]
domains = sorted(domains)

domain = domains[0]
for domain in domains:
    print(f'domain: {domain}')

    out_domain_dir = out_dir / domain

    domain_ldd_out = out_domain_dir / 'ldd.map'
    # if domain_ldd_out.exists():
    #     print(f'domain_ldd_out exists: {domain_ldd_out}')
    #     continue

    mask_dir = parameters_dir / 'cloneMaps' / 'global_parallelization'
    mask_file = mask_dir / f'mask_{domain}.map'
    pcr.setclone(str(mask_file))
    mask = pcr.readmap(str(mask_file))
    mask = pcr.pcr2numpy(mask, 0)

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

    lon_sel = (global_lons >= west) & (global_lons <= east)
    lat_sel = (global_lats <= north) & (global_lats >= south)

    domain_ldd = ldd[np.ix_(lat_sel, lon_sel)]
    domain_ldd[np.isnan(mask)] = 255
    domain_ldd = pcr.numpy2pcr(pcr.Ldd, domain_ldd, mv=255)

    domain_ldd_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_ldd, str(domain_ldd_out))

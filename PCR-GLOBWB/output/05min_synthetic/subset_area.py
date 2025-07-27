import pathlib as pl

import numpy as np
import pcraster as pcr

parameters_dir = pl.Path('../../parameters/global_05min_release')
domain_dir = pl.Path('domains')
out_dir = pl.Path('saves')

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

domains = [d.stem for d in domain_dir.iterdir() if d.is_dir()]
domains = sorted(domains)

domain = domains[0]
for domain in domains:
    print(f'domain: {domain}')

    out_domain_dir = out_dir / domain

    domain_area_out = out_domain_dir / 'cellarea.map'
    # if domain_area_out.exists():
    #     print(f'domain_area_out exists: {domain_area_out}')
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

    domain_area = area[np.ix_(lat_sel, lon_sel)]
    domain_area[np.isnan(mask)] = np.nan
    domain_area = pcr.numpy2pcr(pcr.Scalar, domain_area, mv=np.nan)

    domain_area_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_area, str(domain_area_out))

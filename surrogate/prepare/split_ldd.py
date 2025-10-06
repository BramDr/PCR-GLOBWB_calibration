import pathlib as pl

import numpy as np
import pcraster as pcr

input_dir = pl.Path("input")
out_dir = pl.Path("saves")

ldd_file = input_dir / "ldd.map"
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

lons = np.linspace(
    start=west + cellSize / 2, stop=east - cellSize / 2, num=nrCols
)
lats = np.linspace(
    start=north - cellSize / 2, stop=south + cellSize / 2, num=nrRows
)

input_domain_dir = input_dir / "domains"
domain_mask_files = input_domain_dir.glob("mask_*.map")
domain_mask_files = sorted(domain_mask_files)

domain_mask_file = domain_mask_files[0]
for domain_mask_file in domain_mask_files:
    domain = domain_mask_file.stem.split("_")[-1]
    print(f"domain: {domain}")

    out_domain_dir = out_dir / domain

    pcr.setclone(str(domain_mask_file))
    domain_mask = pcr.readmap(str(domain_mask_file))
    domain_mask = pcr.pcr2numpy(domain_mask, np.nan)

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

    lon_sel = (lons >= west) & (lons <= east)
    lat_sel = (lats <= north) & (lats >= south)

    domain_ldd = ldd[np.ix_(lat_sel, lon_sel)]
    domain_ldd[np.isnan(domain_mask)] = 255
    domain_ldd = pcr.numpy2pcr(pcr.Ldd, domain_ldd, mv=255)

    ldd_out = out_domain_dir / "ldd.map"
    ldd_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_ldd, str(ldd_out))

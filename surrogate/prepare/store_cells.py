import pathlib as pl

import numpy as np
import pandas as pd
import pcraster as pcr

input_dir = pl.Path("input")
out_dir = pl.Path("saves")

mask_file = input_dir / f"mask.map"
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

ids = np.arange(nrCols * nrRows).reshape(nrRows, nrCols)
xs = np.arange(nrCols)
ys = np.arange(nrRows)
lons = np.linspace(
    start=west + cellSize / 2, stop=east - cellSize / 2, num=nrCols
)
lats = np.linspace(
    start=north - cellSize / 2, stop=south + cellSize / 2, num=nrRows
)

mask_sel = mask.ravel() > 0
ids_sel = ids.ravel()[mask_sel]
xs_sel = np.tile(xs, ys.size)[mask_sel]
ys_sel = np.repeat(ys, xs.size)[mask_sel]
lons_sel = np.tile(lons, lats.size)[mask_sel]
lats_sel = np.repeat(lats, lons.size)[mask_sel]

cells = {
    "global_x": xs_sel,
    "global_y": ys_sel,
    "lon": lons_sel,
    "lat": lats_sel,
}
cells = pd.DataFrame(cells, index=ids_sel)

input_domain_dir = input_dir / "domains"
domain_mask_files = input_domain_dir.glob("mask_*.map")
domain_mask_files = sorted(domain_mask_files)

cells["domain"] = None
cells["local_x"] = None
cells["local_y"] = None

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

    domain_ids = ids[np.ix_(lat_sel, lon_sel)]
    domain_xs = np.arange(nrCols)
    domain_ys = np.arange(nrRows)

    domain_mask_sel = domain_mask.ravel() > 0
    domain_ids_sel = domain_ids.ravel()[domain_mask_sel]
    domain_xs_sel = np.tile(domain_xs, domain_ys.size)[domain_mask_sel]
    domain_ys_sel = np.repeat(domain_ys, domain_xs.size)[domain_mask_sel]

    cells.loc[domain_ids_sel, "domain"] = domain
    cells.loc[domain_ids_sel, "local_x"] = domain_xs_sel
    cells.loc[domain_ids_sel, "local_y"] = domain_ys_sel

cells = cells.dropna()
cells = cells.astype(
    {
        "global_x": "int64",
        "global_y": "int64",
        "lon": "float32",
        "lat": "float32",
        "domain": "category",
        "local_x": "int64",
        "local_y": "int64",
    }
)

cells_out = out_dir / "cells.parquet"
cells_out.parent.mkdir(parents=True, exist_ok=True)
cells.to_parquet(cells_out)

import pathlib as pl

import numpy as np
import pcraster as pcr

input_dir = pl.Path("input")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")

area_file = save_dir / "area.map"
pcr.setclone(str(area_file))
area = pcr.readmap(str(area_file))
area = pcr.pcr2numpy(area, np.nan)

ids_file = save_dir / "waterbody_ids.map"
ids = pcr.readmap(str(ids_file))
ids = pcr.pcr2numpy(ids, -1)

types_file = save_dir / "waterbody_type.map"
types = pcr.readmap(str(types_file))
types = pcr.pcr2numpy(types, -1)

outs_file = save_dir / "waterbody_out.map"
outs = pcr.readmap(str(outs_file))
outs = pcr.pcr2numpy(outs, False)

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

    save_domain_dir = save_dir / domain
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

    domain_area = area[np.ix_(lat_sel, lon_sel)]
    domain_area[np.isnan(domain_mask)] = np.nan
    domain_area = pcr.numpy2pcr(pcr.Scalar, domain_area, mv=np.nan)

    domain_ids = ids[np.ix_(lat_sel, lon_sel)]
    domain_ids[np.isnan(domain_mask)] = -1
    domain_ids = pcr.numpy2pcr(pcr.Nominal, domain_ids, mv=-1)

    domain_types = types[np.ix_(lat_sel, lon_sel)]
    domain_types[np.isnan(domain_mask)] = -1
    domain_types = pcr.numpy2pcr(pcr.Nominal, domain_types, mv=-1)

    domain_outs = outs[np.ix_(lat_sel, lon_sel)]
    domain_outs[np.isnan(domain_mask)] = False
    domain_outs = pcr.numpy2pcr(pcr.Boolean, domain_outs, mv=False)

    area_out = out_domain_dir / "area.map"
    area_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_area, str(area_out))

    types_out = out_domain_dir / "waterbody_type.map"
    types_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_types, str(types_out))

    ids_out = out_domain_dir / "waterbody_ids.map"
    ids_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_ids, str(ids_out))

    outs_out = out_domain_dir / "waterbody_out.map"
    outs_out.parent.mkdir(parents=True, exist_ok=True)
    pcr.report(domain_outs, str(outs_out))

import pathlib as pl

import numpy as np
import pcraster as pcr
import xarray as xr

input_dir = pl.Path("input")
out_dir = pl.Path("saves")

ldd_file = input_dir / "ldd.map"
pcr.setclone(str(ldd_file))
ldd = pcr.readmap(str(ldd_file))

area_file = input_dir / "area.map"
area = pcr.readmap(str(area_file))

waterbody_file = input_dir / "waterbodies.nc"
with xr.open_dataset(waterbody_file) as ds:
    ds = ds.squeeze()
    ds = ds.sel(time="2010-01-01", method="nearest")

waterbody_type = ds.waterBodyTyp
waterbody_id = ds.waterBodyIds
waterbody_fraction = ds.fracWaterInp
reservoir_area = ds.resSfAreaInp
reservoir_capacity = ds.resMaxCapInp

waterbody_type = pcr.numpy2pcr(
    dataType=pcr.Nominal, array=waterbody_type.values, mv=np.nan
)
waterbody_id = pcr.numpy2pcr(
    dataType=pcr.Nominal, array=waterbody_id.values, mv=np.nan
)
waterbody_fraction = pcr.numpy2pcr(
    dataType=pcr.Scalar, array=waterbody_fraction.values, mv=np.nan
)
reservoir_area = pcr.numpy2pcr(
    dataType=pcr.Scalar, array=reservoir_area.values, mv=np.nan
)
reservoir_capacity = pcr.numpy2pcr(
    dataType=pcr.Scalar, array=reservoir_capacity.values, mv=np.nan
)

# Find waterbody outflow points
catchment_total = pcr.catchmenttotal(pcr.scalar(1), ldd)
catchment_maximum = pcr.areamaximum(catchment_total, waterbody_id)
waterbody_out = pcr.ifthen(catchment_total == catchment_maximum, waterbody_id)
waterbody_order = pcr.areaorder(pcr.scalar(waterbody_out), waterbody_out)
waterbody_out = pcr.ifthen(waterbody_order == 1.0, waterbody_out)
waterbody_out = pcr.ifthen(waterbody_id != 0, waterbody_out)

# Correct waterbodies based on subcatchment
subcatchment = pcr.subcatchment(ldd, waterbody_out)
waterbody_id = pcr.ifthen(waterbody_id != 0, subcatchment)
waterbody_out = pcr.ifthen(waterbody_out != 0, pcr.spatial(pcr.boolean(1)))

# Calculate waterbody area
reservoir_area = pcr.areaaverage(reservoir_area, waterbody_id)
reservoir_area = pcr.cover(reservoir_area, 0.0)
waterbody_area = pcr.cover(waterbody_fraction * area, 0.0)
waterbody_area = pcr.areatotal(waterbody_area, waterbody_id)
waterbody_area = pcr.max(waterbody_area, reservoir_area)
waterbody_area = pcr.ifthen(waterbody_area > 0.0, waterbody_area)

# Correct waterbodies based on area
waterbody_id = pcr.ifthen(waterbody_area > 0.0, waterbody_id)
waterbody_out = pcr.ifthen(waterbody_id != 0, waterbody_out)

# Calculate waterbody types based on type majority
waterbody_type = pcr.ifthen(waterbody_type != 0, waterbody_type)
waterbody_type = pcr.ifthen(waterbody_id != 0, waterbody_type)
waterbody_type = pcr.areamajority(waterbody_type, waterbody_id)
waterbody_type = pcr.ifthen(waterbody_type != 0, waterbody_type)
waterbody_type = pcr.ifthen(waterbody_id != 0, waterbody_type)

# Correct waterbodies based on type
waterbody_id = pcr.ifthen(waterbody_type != 0, waterbody_id)
waterbody_out = pcr.ifthen(waterbody_id != 0, waterbody_out)

# Calculate waterbody capacity
reservoir_capacity = pcr.ifthen(reservoir_capacity > 0.0, reservoir_capacity)
reservoir_capacity = pcr.areaaverage(reservoir_capacity, waterbody_id)
waterbody_capacity = pcr.cover(reservoir_capacity, 0.0)
waterbody_capacity = pcr.ifthen(waterbody_id != 0, waterbody_capacity)
waterbody_type = pcr.ifthen(waterbody_type != 0, waterbody_type)
waterbody_type_natural = pcr.ifthenelse(waterbody_type == 2, 1, waterbody_type)
waterbody_type = pcr.ifthenelse(
    waterbody_capacity > 0.0, waterbody_type, waterbody_type_natural
)

# Correct waterbodies based on capacity
waterbody_type = pcr.ifthen(waterbody_area > 0.0, waterbody_type)
waterbody_type = pcr.ifthen(waterbody_type != 0, waterbody_type)
waterbody_id = pcr.ifthen(waterbody_type != 0, waterbody_id)
waterbody_out = pcr.ifthen(waterbody_id != 0, waterbody_out)

# Save
area_out = out_dir / "area.map"
area_out.parent.mkdir(parents=True, exist_ok=True)
pcr.report(area, str(area_out))

waterbody_type_out = out_dir / "waterbody_type.map"
waterbody_type_out.parent.mkdir(parents=True, exist_ok=True)
pcr.report(waterbody_type, str(waterbody_type_out))

waterbody_id_out = out_dir / "waterbody_ids.map"
waterbody_id_out.parent.mkdir(parents=True, exist_ok=True)
pcr.report(waterbody_id, str(waterbody_id_out))

waterbody_out_out = out_dir / "waterbody_out.map"
waterbody_out_out.parent.mkdir(parents=True, exist_ok=True)
pcr.report(waterbody_out, str(waterbody_out_out))

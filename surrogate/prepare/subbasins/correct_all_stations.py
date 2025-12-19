import pathlib as pl
import pandas as pd
import numpy as np
import pcraster as pcr
import xarray as xr

base_dir = pl.Path("../saves")
save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
distance = 0.25

stations_file = save_dir / "all_stations.parquet"
stations = pd.read_parquet(stations_file)

accumulation_file = base_dir / "accumulation.map"
pcr.setclone(str(accumulation_file))
accumulation = pcr.readmap(str(accumulation_file))
accumulation = pcr.pcr2numpy(accumulation, 0) * 1e-6
ids = np.arange(accumulation.size).reshape(accumulation.shape)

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

accumulation = xr.DataArray(
    accumulation, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
).astype("float32")
ids = xr.DataArray(
    ids, dims=("lat", "lon"), coords={"lat": lats, "lon": lons}
).astype("int64")
ids = ids.where(accumulation > 0)
accumulation = accumulation.where(accumulation > 0)

stations["corrected_lat"] = None
stations["corrected_long"] = None
stations["corrected_area"] = None
stations["corrected_id"] = None

index = stations.index[0]
for index in stations.index:
    grdc_no = stations.at[index, "grdc_no"]
    lat = stations.at[index, "lat"]
    lon = stations.at[index, "long"]
    area = stations.at[index, "area"]
    print(f"grdc_no: {grdc_no}")

    cnearby = accumulation.sel(
        lat=slice(lat + distance, lat - distance),
        lon=slice(lon - distance, lon + distance),
    )
    if cnearby.sum() == 0:
        continue

    cdiff = np.abs(cnearby - area)
    cmin = cdiff.where(cdiff == cdiff.min(), drop=True)
    cmin = cmin.sel(lat=lat, lon=lon, method="nearest")

    clat = cmin.lat.values
    clon = cmin.lon.values
    accumulation_point = accumulation.sel(lat=clat, lon=clon, method="nearest")
    ids_point = ids.sel(lat=clat, lon=clon, method="nearest")

    stations.at[index, "corrected_lat"] = clat
    stations.at[index, "corrected_long"] = clon
    stations.at[index, "corrected_area"] = accumulation_point.values
    stations.at[index, "corrected_id"] = ids_point.values

stations = stations.loc[stations["corrected_lat"].notnull()]
stations = stations.astype(
    {
        "corrected_lat": "float32",
        "corrected_long": "float32",
        "corrected_area": "float32",
        "corrected_id": "int64",
    }
)

stations_out = out_dir / "all_stations.parquet"
stations_out.parent.mkdir(parents=True, exist_ok=True)
stations.to_parquet(stations_out)

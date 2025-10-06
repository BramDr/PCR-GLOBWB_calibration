import pathlib as pl

import pandas as pd
import pcraster as pcr

save_dir = pl.Path("saves")

cells_file = save_dir / "cells.parquet"
cells = pd.read_parquet(cells_file)

ldd_file = save_dir / "ldd.parquet"
ldd = pd.read_parquet(ldd_file)

waterbody_type_file = save_dir / "waterbody_type.map"
pcr.setclone(str(waterbody_type_file))
waterbody_type = pcr.readmap(str(waterbody_type_file))
waterbody_type = pcr.pcr2numpy(map=waterbody_type, mv=0)

waterbody_id_file = save_dir / "waterbody_ids.map"
waterbody_id = pcr.readmap(str(waterbody_id_file))
waterbody_id = pcr.pcr2numpy(map=waterbody_id, mv=0)

waterbody_out_file = save_dir / "waterbody_out.map"
waterbody_out = pcr.readmap(str(waterbody_out_file))
waterbody_out = pcr.pcr2numpy(map=waterbody_out, mv=0)

ldd["waterbody_type"] = waterbody_type[cells["global_y"], cells["global_x"]]
ldd["waterbody_id"] = waterbody_id[cells["global_y"], cells["global_x"]]
ldd["waterbody_out"] = waterbody_out[cells["global_y"], cells["global_x"]]

ldd["downstream_waterbody_id"] = ldd.loc[
    ldd["downstream"], "waterbody_id"
].values
ldd["waterbody_transfer"] = (
    ldd["waterbody_id"] != ldd["downstream_waterbody_id"]
)
ldd["waterbody_outflow"] = (ldd["waterbody_id"] != 0) & (
    ldd["pit"] | ldd["waterbody_transfer"]
)

out_map = ldd.loc[ldd["waterbody_out"] == 1]
out_map = out_map[["waterbody_id"]].reset_index()
out_map = out_map.set_index("waterbody_id")
out_map_add = pd.DataFrame({"index": -1}, index=[0])
out_map = pd.concat([out_map, out_map_add])
ldd["downstream_waterbody"] = out_map.loc[
    ldd["downstream_waterbody_id"]
].values

ldd = ldd.astype(
    {
        "waterbody_id": "int32",
        "waterbody_type": "int8",
        "waterbody_out": "bool",
        "downstream_waterbody_id": "int32",
        "waterbody_transfer": "bool",
        "waterbody_outflow": "bool",
        "downstream_waterbody": "int64",
    }
)

ldd.to_parquet(ldd_file)

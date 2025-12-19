import matplotlib.pyplot as plt
import pathlib as pl
import pandas as pd

input_dir = pl.Path("../input")
out_dir = pl.Path("saves")

grdc_file = input_dir / "GRDC_stations.xlsx"
grdc = pd.read_excel(grdc_file)
print(f"grdc.index.size: {grdc.index.size}")

grdc = grdc.loc[grdc["area"] > 0]
print(f"grdc.index.size: {grdc.index.size}")

grdc = grdc.loc[grdc["d_start"] < 2010]
print(f"grdc.index.size: {grdc.index.size}")

grdc = grdc.loc[grdc["d_end"] > 2000]
print(f"grdc.index.size: {grdc.index.size}")

plt.scatter(grdc["long"], grdc["lat"], s=1)
plt.show()

grdc = grdc[["grdc_no", "lat", "long", "area", "d_start", "d_end"]]
grdc = grdc.astype(
    {
        "grdc_no": "int64",
        "lat": "float32",
        "long": "float32",
        "area": "float32",
        "d_start": "int16",
        "d_end": "int16",
    }
)
grdc = grdc.reset_index(drop=True)

grdc_out = out_dir / "all_stations.parquet"
grdc_out.parent.mkdir(parents=True, exist_ok=True)
grdc.to_parquet(grdc_out)

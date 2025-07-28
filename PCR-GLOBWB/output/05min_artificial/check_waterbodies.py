import pathlib as pl
import os

upstream_dir = pl.Path("domains")
upstream_files = upstream_dir.rglob("upstreamDischargeAgg_dailyTot_output.nc")
upstream_files = sorted(upstream_files)

print(f"Found {len(upstream_files)} error files in {upstream_dir}")

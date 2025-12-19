import pathlib as pl
import pcraster as pcr

base_dir = pl.Path("input")
out_dir = pl.Path("saves")

ldd_file = base_dir / "ldd.map"
pcr.setclone(str(ldd_file))
ldd = pcr.readmap(str(ldd_file))

area_file = base_dir / "area.map"
area = pcr.readmap(str(area_file))

accumulation = pcr.accumulationtotal(area, ldd)
accumulation_out = out_dir / "accumulation.map"
accumulation_out.parent.mkdir(parents=True, exist_ok=True)
pcr.report(accumulation, str(accumulation_out))

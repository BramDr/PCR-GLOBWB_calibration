import pathlib as pl
import glob

output_dir = pl.Path("output/05min_artificial")
netcdf_dirs = glob.glob(str(output_dir / "**/netcdf/"), recursive=True)
netcdf_dirs = [pl.Path(d) for d in netcdf_dirs]
netcdf_dirs = sorted(netcdf_dirs)
for netcdf_dir in netcdf_dirs:
    if netcdf_dir.is_dir():
        for file in netcdf_dir.rglob("*"):
            file.unlink()
        netcdf_dir.rmdir()

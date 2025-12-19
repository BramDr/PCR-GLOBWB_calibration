import pathlib as pl
import glob

output_dir = pl.Path("output/05min_synthetic")
# function = "lin_lin"
# function = "lin_ilin"
# function = "lin_lin_ilin"
# function = "lin_pow"
# function = "lin_ipow"
# function = "lin_root"
# function = "lin_iroot"
# function = "lin_pow_ipow"
# function = "lin_root_iroot"

netcdf_dirs = glob.glob(
    str(output_dir / f"**/functions/{function}/**/netcdf/"), recursive=True
)
netcdf_dirs = [pl.Path(d) for d in netcdf_dirs]
netcdf_dirs = sorted(netcdf_dirs)
for netcdf_dir in netcdf_dirs:
    if netcdf_dir.is_dir():
        for file in netcdf_dir.rglob("*"):
            file.unlink()
        netcdf_dir.rmdir()

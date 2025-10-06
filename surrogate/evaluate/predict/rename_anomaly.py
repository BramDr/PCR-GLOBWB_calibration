import pathlib as pl

base_dir = pl.Path(".")

err_files = base_dir.rglob("*_anomaly*_canomaly*")
for err_file in err_files:
    print(f"Unlinking {err_file}")
    err_file.unlink()

err_files = base_dir.rglob("*_canomaly*_anomaly*")
for err_file in err_files:
    print(f"Unlinking {err_file}")
    err_file.unlink()

flux_files = base_dir.rglob("*_anomaly_flux*")
for flux_file in flux_files:
    new_name = flux_file.with_name(
        flux_file.name.replace("anomaly_flux", "flux_anomaly")
    )
    print(f"Renaming {flux_file} to {new_name}")
    flux_file.rename(new_name)

mean_files = base_dir.rglob("*_anomaly_mean*")
for mean_file in mean_files:
    new_name = mean_file.with_name(
        mean_file.name.replace("anomaly_mean", "mean_anomaly")
    )
    print(f"Renaming {mean_file} to {new_name}")
    mean_file.rename(new_name)

flux_files = base_dir.rglob("*_canomaly_flux*")
for flux_file in flux_files:
    new_name = flux_file.with_name(
        flux_file.name.replace("canomaly_flux", "flux_canomaly")
    )
    print(f"Renaming {flux_file} to {new_name}")
    flux_file.rename(new_name)

mean_files = base_dir.rglob("*_canomaly_mean*")
for mean_file in mean_files:
    new_name = mean_file.with_name(
        mean_file.name.replace("canomaly_mean", "mean_canomaly")
    )
    print(f"Renaming {mean_file} to {new_name}")
    mean_file.rename(new_name)

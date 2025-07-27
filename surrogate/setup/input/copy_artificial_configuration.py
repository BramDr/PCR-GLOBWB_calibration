import pathlib as pl

configuration_file = pl.Path(
    "../../../PCR-GLOBWB/configuration/05min_artificial.ini"
)
dir_out = pl.Path(".")
configuration_name = "configuration_artificial.ini"

configuration_out = dir_out / configuration_name

# replace patterns in configuration file
with open(configuration_file, "r") as file:
    configuration = file.read()

configuration_out.parent.mkdir(parents=True, exist_ok=True)
with open(configuration_out, "w") as file:
    file.write(configuration)

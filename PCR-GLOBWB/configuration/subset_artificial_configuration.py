import pathlib as pl
import sys

domains = [f"M{d:02d}" for d in range(1, 54)]

# Optionally pass the file(s) to subset, e.g. the independent parameter run
configuration_files = [pl.Path(f) for f in sys.argv[1:]] or [pl.Path("05min_artificial.ini")]

configuration_file = configuration_files[0]
for configuration_file in configuration_files:
    print(f"configuration_file: {configuration_file}")

    domain = domains[0]
    for domain in domains:
        print(f"domain: {domain}")

        configuration_out = (
            pl.Path(configuration_file.stem) / "domains" / domain
        )
        configuration_out = configuration_out / configuration_file.name

        # replace patterns in configuration file
        with open(configuration_file, "r") as file:
            configuration = file.read().format(domain=domain)

        configuration_out.parent.mkdir(parents=True, exist_ok=True)
        with open(configuration_out, "w") as file:
            file.write(configuration)

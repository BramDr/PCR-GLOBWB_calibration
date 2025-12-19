import pathlib as pl

domains = [f"M{d:02d}" for d in range(1, 54)]
functions = [
    "lin_lin",
    "lin_ilin",
    "lin_pow",
    "lin_ipow",
    "lin_root",
    "lin_iroot",
    "lin_lin_ilin",
    "lin_pow_ipow",
    "lin_root_iroot",
]

configuration_files = [pl.Path("05min_synthetic.ini")]

configuration_file = configuration_files[0]
for configuration_file in configuration_files:
    print(f"configuration_file: {configuration_file}")

    domain = domains[0]
    for domain in domains:
        print(f"domain: {domain}")

        function = functions[0]
        for function in functions:
            print(f"function: {function}")

            configuration_out = (
                pl.Path(configuration_file.stem)
                / "domains"
                / domain
                / "functions"
                / function
            )
            configuration_out = configuration_out / configuration_file.name

            # replace patterns in configuration file
            with open(configuration_file, "r") as file:
                configuration = file.read().format(
                    domain=domain, function=function
                )

            configuration_out.parent.mkdir(parents=True, exist_ok=True)
            with open(configuration_out, "w") as file:
                file.write(configuration)

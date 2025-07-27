import pathlib as pl


class SafeMap(dict):
    def __missing__(self, key):
        return f"{{{key}}}"


configuration_file = pl.Path(
    "../../../PCR-GLOBWB/configuration/05min_synthetic.ini"
)
dir_out = pl.Path(".")
functions_subdir = pl.Path("functions")
configuration_name = "configuration_synthetic.ini"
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

configuration_out = dir_out / configuration_name

# replace patterns in configuration file
with open(configuration_file, "r") as file:
    configuration = file.read()

configuration_out.parent.mkdir(parents=True, exist_ok=True)
with open(configuration_out, "w") as file:
    file.write(configuration)

for function in functions:
    print(f"function: {function}")

    dir_functions_out = dir_out / functions_subdir
    dir_function_out = dir_functions_out / function
    configuration_out = dir_function_out / configuration_name

    # replace patterns in configuration file
    with open(configuration_file, "r") as file:
        configuration = file.read().format_map(SafeMap({"function": function}))

    configuration_out.parent.mkdir(parents=True, exist_ok=True)
    with open(configuration_out, "w") as file:
        file.write(configuration)

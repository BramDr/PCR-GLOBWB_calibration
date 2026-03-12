import pathlib as pl
import pickle as pkl

parameter_names = {
    "arnoBeta": ("infiltration", "infiltration exponent"),
    "KSat1": ("upper soil", "upper saturated conductivity"),
    "poreSizeBeta1": ("upper soil", "upper conductivity exponent"),
    "KSat2": ("lower soil", "lower saturated conductivity"),
    "poreSizeBeta2": ("lower soil", "lower conductivity exponent"),
    "recessionCoeff": ("baseflow", "recession coefficient"),
    "baseflow_exponent": ("baseflow", "baseflow exponent"),
    "manningsN": ("routing", "Manning's roughness coefficient"),
    "degreeDayFactor": ("snow", "degree day factor"),
}
feature_names = {
    "soil_sand-upper_spat-avg": ("upper soil", "upper sand content"),
    "soil_clay-upper_spat-avg": ("upper soil", "upper clay content"),
    "soil_organic-upper_spat-avg": (
        "upper soil",
        "upper organic carbon content",
    ),
    "soil_sand-lower_spat-avg": ("lower soil", "lower sand content"),
    "soil_clay-lower_spat-avg": ("lower soil", "lower clay content"),
    "soil_organic-lower_spat-avg": (
        "lower soil",
        "lower organic carbon content",
    ),
    "topography_elevation_spat-avg": ("topography", "elevation"),
    "topography_slopelength": ("topography", "slope length"),
    "topography_tanslope": ("topography", "slope tangent"),
    "topography_catchmentarea": ("topography", "catchment area"),
    "meteo_precipitation_temp-avg": ("meteorology", "precipitation"),
    "meteo_temperature_temp-avg": ("meteorology", "temperature"),
    "lithology_porosity_spat-avg": ("lithology", "porosity"),
    "lithology_logpermeability_spat-avg": ("lithology", "log permeability"),
    "lithology_thickness_spat-avg": ("lithology", "thickness"),
    "landcover_lai_temp-avg": ("landcover", "leaf area index"),
}

functions_dir = pl.Path("../../setup/transfer/functions")


functions = [d.stem for d in functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

function = functions[4]
for function in functions:
    print(f"function: {function}")

    functions_function_dir = functions_dir / function

    instance_files = functions_function_dir.rglob("*_func.pkl")
    instance_files = sorted(instance_files)

    parameter, (pdomain, pname) = list(parameter_names.items())[0]
    for parameter, (pdomain, pname) in parameter_names.items():

        string = f"{pname}"

        instance_file = functions_function_dir / f"{parameter}_func.pkl"
        with open(instance_file, "rb") as f:
            instance = pkl.load(f)

        for i, subfn in enumerate(instance.fns):
            feature = subfn.feature
            weight = subfn.weight

            exponent = None
            if hasattr(subfn, "exponent"):
                exponent = subfn.exponent

            fdomain, fname = feature_names[feature]

            string += f" & {weight:.2f}"
            string += f" & {fname}"
            if exponent is not None:
                string += f" & {exponent:.0f}"
            string += " \\\\\n"

        string = string.rstrip("\n")
        print(string)

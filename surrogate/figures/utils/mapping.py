experiment_colors = {
    "exp1a": "#00e673",
    "exp1b": "#008040",
    "exp2c": "#663300",
    "exp2bc": "#994d00",
    "exp2b": "#cc6600",
    "exp2a": "#ff8000",
    "exp3c": "#330066",
    "exp3bc": "#4d0099",
    "exp3b": "#6600cc",
    "exp3a": "#8000ff",
}

experiment_primary_names = {
    "exp1a": "Experiment 1",
    "exp1b": "Experiment 1",
    "exp2a": "Experiment 2",
    "exp2b": "Experiment 2",
    "exp2bc": "Experiment 2",
    "exp2c": "Experiment 2",
    "exp3a": "Experiment 3",
    "exp3b": "Experiment 3",
    "exp3bc": "Experiment 3",
    "exp3c": "Experiment 3",
}
experiment_secondary_names = {
    "exp1a": "A",
    "exp1b": "B",
    "exp2a": "A",
    "exp2b": "B",
    "exp2bc": "C",
    "exp2c": "D",
    "exp3a": "A",
    "exp3b": "B",
    "exp3bc": "C",
    "exp3c": "D",
}

experiment_names = {
    k: v + experiment_secondary_names[k]
    for k, v in experiment_primary_names.items()
}

parameter2_mapping = {
    "forest_arno_beta": "arnoBeta",
    "forest_degree_day_factor": "degreeDayFactor",
    "routing_mannings_n_agg": "manningsN",
    "routing_mannings_n": "manningsN",
    "landSurface_upper_poresize_beta": "poreSizeBeta1",
    "landSurface_lower_poresize_beta": "poreSizeBeta2",
    "landSurface_upper_saturated_conductivity": "KSat1",
    "landSurface_lower_saturated_conductivity": "KSat2",
    "groundwater_baseflow_exponent": "baseflow_exponent",
    "groundwater_recession_coefficient": "recessionCoeff",
}

parameter_names = {
    "KSat1": "soil upper saturated conductivity",
    "KSat2": "soil lower saturated conductivity",
    "poreSizeBeta1": "soil upper conductivity exponent",
    "poreSizeBeta2": "soil lower conductivity exponent",
    "arnoBeta": "infiltration exponent",
    "baseflow_exponent": "baseflow recession exponent",
    "recessionCoeff": "baseflow recession coefficient",
    "degreeDayFactor": "snow degree day factor",
    "manningsN": "routing Manning's roughness coefficient",
}

parameter_short_names = {
    "KSat1": "soil upper sat. cond.",
    "KSat2": "soil lower sat. cond.",
    "poreSizeBeta1": "soil upper cond. exp.",
    "poreSizeBeta2": "soil lower cond. exp.",
    "arnoBeta": "infiltration exp.",
    "baseflow_exponent": "baseflow recession exp.",
    "recessionCoeff": "baseflow recession coeff.",
    "degreeDayFactor": "snow degree day factor",
    "manningsN": "routing Manning's rough. coeff.",
}

parameter2_names = {
    k: parameter_names[v] for k, v in parameter2_mapping.items()
}

parameter2_short_names = {
    k: parameter_short_names[v] for k, v in parameter2_mapping.items()
}

function_names = {
    "lin_lin": "linear",
    "lin_ilin": "inv-linear",
    "lin_pow": "power",
    "lin_ipow": "inv-power",
    "lin_root": "root",
    "lin_iroot": "inv-root",
    "lin_lin_ilin": "linear + inv-linear",
    "lin_pow_ipow": "power + inv-power",
    "lin_root_iroot": "root + inv-root",
}

observation_names = {
    "evapotranspiration": "Evapotranspiration",
    "runoff": "Runoff",
    "upper_storage": "Soil upper storage",
    "upper_storage_anomaly": "Soil upper storage anomaly",
    "total_water_thickness": "Total water thickness",
    "total_water_thickness_anomaly": "Total water thickness anomaly",
    "snow_water_equivalent_active": "Snow cover",
    "discharge_flux": "Discharge",
}

observation_short_names = {
    "evapotranspiration": "evapotranspiration",
    "runoff": "runoff",
    "upper_storage": "soil upper stor.",
    "upper_storage_anomaly": "soil upper stor. anom.",
    "total_water_thickness": "total water thick.",
    "total_water_thickness_anomaly": "total water thick. anom.",
    "snow_water_equivalent_active": "snow cover",
    "discharge_flux": "discharge",
}

metric_names = {
    "kge": "Kling-Gupta Efficiency",
    "r": "Pearson correlation coefficient",
    "alpha": "Standard deviation ratio",
    "beta": "Bias ratio",
}

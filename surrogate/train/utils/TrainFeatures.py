order_transfer_features = (
    "transfee_routing_discharge_flux",
    (
        "transfee_routing_x",
        (
            "transfee_routing_upstream_discharge_flux",
            "transfee_routing_upstream_discharge_mean",
        ),
    ),
)
order_transfer_routing_features = (
    "transfee_discharge_flux",
    (
        "transfee_x",
        (
            "transfee_upstream_discharge_flux",
            "transfee_upstream_discharge_mean",
        ),
    ),
)
transfer_integrate_features = {
    "landsurface_x": {
        "arnoBeta": "landsurface_forest_arno_beta",
        "baseflow_exponent": "landsurface_groundwater_baseflow_exponent",
        "degreeDayFactor": "landsurface_forest_degree_day_factor",
        "KSat1": "landsurface_landSurface_upper_saturated_conductivity",
        "KSat2": "landsurface_landSurface_lower_saturated_conductivity",
        "poreSizeBeta1": "landsurface_landSurface_upper_poresize_beta",
        "poreSizeBeta2": "landsurface_landSurface_lower_poresize_beta",
        "manningsN": "landsurface_routing_mannings_n",
        "recessionCoeff": "landsurface_groundwater_recession_coefficient",
    },
    "routing_x": {
        "manningsN": "routing_routing_mannings_n_agg",
    },
}
transfer_integrate_routing_features = {
    "x": {
        "manningsN": "routing_mannings_n_agg",
    },
}
surrogate_integrate_features = {
    "x": {"runoff": ("runoff_flux", "runoff_mean")}
}
derive_features = {
    "input": {
        "influx": ["upstream_discharge_flux", "runoff_flux"],
        "outflux": ["surface_abstraction_flux"],
    },
    "output": {"influx": [], "outflux": ["surface_evaporation_flux"]},
    "storage": "surface_storage_flux_anomaly",
    "derive": "discharge_flux",
}

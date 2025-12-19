transfer_routing_order_features = (
    "routing_discharge_flux",
    (
        "routing_x",
        (
            "routing_upstream_discharge_flux",
            "routing_upstream_discharge_mean",
        ),
    ),
)
transfer_order_features = (
    f"transfee_{transfer_routing_order_features[0]}",
    (
        f"transfee_{transfer_routing_order_features[0][0]}",
        (
            f"transfee_{transfer_routing_order_features[1][1][0]}",
            f"transfee_{transfer_routing_order_features[1][1][1]}",
        ),
    ),
)

landsurface_integrate_features = {
    "arnoBeta": "forest_arno_beta",
    "baseflow_exponent": "groundwater_baseflow_exponent",
    "degreeDayFactor": "forest_degree_day_factor",
    "KSat1": "landSurface_upper_saturated_conductivity",
    "KSat2": "landSurface_lower_saturated_conductivity",
    "poreSizeBeta1": "landSurface_upper_poresize_beta",
    "poreSizeBeta2": "landSurface_lower_poresize_beta",
    "manningsN": "routing_mannings_n",
    "recessionCoeff": "groundwater_recession_coefficient",
}
routing_integrate_features = {
    "manningsN": "routing_mannings_n_agg",
}
transfer_landsurface_integrate_features = {
    "x": landsurface_integrate_features,
}
transfer_routing_integrate_features = {
    "x": routing_integrate_features,
}
transfer_integrate_features = {
    **{
        f"landsurface_{k}": {kk: f"landsurface_{vv}" for kk, vv in v.items()}
        for k, v in transfer_landsurface_integrate_features.items()
    },
    **{
        f"routing_{k}": {kk: f"routing_{vv}" for kk, vv in v.items()}
        for k, v in transfer_routing_integrate_features.items()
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

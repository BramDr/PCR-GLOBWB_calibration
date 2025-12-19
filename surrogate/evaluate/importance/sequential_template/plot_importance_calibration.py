import pathlib as pl

import pandas as pd
import plotnine as pn

save_dir = pl.Path("../../../importance/{train_subdir}/saves")
out_dir = pl.Path("saves")
dataset = "output"

calibration_parameters = [
    "forest_arno_beta",
    "forest_degree_day_factor",
    "landSurface_upper_poresize_beta",
    "landSurface_lower_poresize_beta",
    "landSurface_upper_saturated_conductivity",
    "landSurface_lower_saturated_conductivity",
    "routing_mannings_n",
    "groundwater_baseflow_exponent",
    "groundwater_recession_coefficient",
    "routing_mannings_n_agg",
]
hydrological_targets = [
    "evapotranspiration",
    "upper_storage_anomaly",
    "total_water_thickness_anomaly",
    "snow_water_equivalent_active",
    "discharge_flux",
    "surface_storage_flux_anomaly",
]

save_dataset_dirs = save_dir.rglob(f"{dataset}/")
save_dataset_dirs = sorted(save_dataset_dirs)

save_dataset_dir = save_dataset_dirs[0]
for save_dataset_dir in save_dataset_dirs:
    dataset_dir = save_dataset_dir.relative_to(save_dir)
    print(f"dataset_dir: {dataset_dir}")

    out_dataset_dir = out_dir / dataset_dir

    importance_files = save_dataset_dir.rglob("*_importance.csv")
    importance_files = sorted(importance_files)

    importances = []
    for importance_file in importance_files:
        importance = pd.read_csv(importance_file)
        importances.append(importance)
    importance = pd.concat(importances)

    importance = importance.groupby(["in_feature", "out_feature"])
    importance = importance.agg({"mse": "mean"})
    importance = importance.reset_index()

    importance = importance.loc[
        importance["in_feature"].isin(calibration_parameters)
        & importance["out_feature"].isin(hydrological_targets)
    ]

    importance_agg = importance.groupby("in_feature")
    importance_agg = importance_agg.agg({"mse": "mean"})
    importance_agg = importance_agg.reset_index()
    importance_agg = importance_agg.sort_values(by="mse", ascending=False)
    input_features = importance_agg["in_feature"].values

    ggplt = pn.ggplot()
    ggplt += pn.geom_bar(
        data=importance,
        mapping=pn.aes(
            x="in_feature",
            y="mse",
            color="out_feature",
            fill="out_feature",
        ),
        stat="identity",
        position="dodge",
    )
    ggplt += pn.scale_x_discrete(
        name="input feature",
        limits=input_features,
    )
    ggplt += pn.scale_y_continuous(name="importance")
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        axis_text_x=pn.element_text(rotation=45, hjust=1),
    )

    plot_out = out_dataset_dir.parent / (
        out_dataset_dir.stem + "_calibration_imp.pdf"
    )
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    ggplt.save(filename=plot_out)

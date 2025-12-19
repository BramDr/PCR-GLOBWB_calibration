import pathlib as pl

import pandas as pd
import plotnine as pn

save_dir = pl.Path("saves/test")
out_dir = pl.Path("saves")

feature_names = {
    "runoff": "Runoff",
    "evapotranspiration": "Evapotranspiration",
    "snow_water_equivalent": "Snow water equivalent",
    "total_water_thickness": "Total water thickness",
    "upper_storage": "Upper soil moisture",
    "snow_water_equivalent_active": "Snow water equivalent active",
    "total_water_thickness_anomaly": "Total water thickness anomaly",
    "upper_storage_anomaly": "Upper soil moisture anomaly",
    "discharge_flux": "Discharge (flux)",
    "discharge_mean": "Discharge (mean)",
    "surface_evaporation_flux": "Evaporation (flux)",
    "surface_evaporation_mean": "Evaporation (mean)",
    "surface_storage_flux": "Storage (flux)",
    "surface_storage_mean": "Storage (mean)",
    "surface_storage_flux_anomaly": "Storage anomaly (flux)",
    "surface_storage_mean_anomaly": "Storage anomaly (mean)",
}
metric_names = {
    "kge": "Kling-Gupta Efficiency (KGE)",
    "r": "Pearson's r",
    "alpha": "Standard deviation ratio (α)",
    "beta": "Mean ratio (β)",
}

performance_files = save_dir.rglob("performance.csv")
performance_files = sorted(performance_files)

performances = []

performance_file = performance_files[0]
for performance_file in performance_files:
    performance = pd.read_csv(performance_file)
    performances.append(performance)
performance = pd.concat(performances, ignore_index=True)

plot_df = performance.copy()

feature_names_sel = {
    k: v for k, v in feature_names.items() if k in plot_df["feature"].unique()
}
plot_df["feature"] = plot_df["feature"].replace(feature_names_sel)
plot_df["feature"] = pd.Categorical(
    plot_df["feature"],
    categories=list(feature_names_sel.values()),
    ordered=True,
)

plot_df_agg = plot_df.groupby(["feature"])
plot_df_agg = plot_df_agg.agg(
    {
        "kge": "median",
        "r": "median",
        "alpha": "median",
        "beta": "median",
    }
)
plot_df_agg = plot_df_agg.reset_index()

ggplts = []

for metric, metric_name in metric_names.items():
    medians = plot_df_agg[["feature", metric]]

    ggplt = pn.ggplot()
    ggplt += pn.stat_ecdf(data=plot_df, mapping=pn.aes(x=metric))
    ggplt += pn.geom_vline(
        data=medians,
        mapping=pn.aes(xintercept=metric),
        linetype="dashed",
    )
    ggplt += pn.facet_wrap("~feature", ncol=1)
    ggplt += pn.scale_x_continuous(name=metric_name)
    ggplt += pn.scale_y_continuous(
        name="Cumulative probability", limits=(0, 1)
    )
    ggplt += pn.coord_cartesian(xlim=(-1, 1))
    ggplt += pn.ggtitle("Performance")
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        figure_size=(4, 10),
        legend_position="bottom",
        legend_direction="vertical",
    )
    # ggplt.show()
    ggplts.append(ggplt)

plot_out = out_dir / "performance.pdf"
plot_out.parent.mkdir(parents=True, exist_ok=True)
pn.save_as_pdf_pages(ggplts, plot_out)

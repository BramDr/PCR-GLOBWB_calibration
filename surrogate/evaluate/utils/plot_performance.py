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
    "None": "",
}
metric_names = {
    "kge": "Kling-Gupta Efficiency (KGE)",
    "r": "Pearson's r",
    "alpha": "Standard deviation ratio (α)",
    "beta": "Mean ratio (β)",
}
metric_limits = {
    "kge": (-1, 1),
    "r": (-1, 1),
    "alpha": (0.5, 2),
    "beta": (0.5, 2),
}


def plot_performance(
    save_dir: pl.Path,
    out_dir: pl.Path,
):
    performance_files = save_dir.rglob("*_perf.csv")
    performance_files = sorted(performance_files)

    performances = []

    performance_file = performance_files[0]
    for performance_file in performance_files:
        performance = pd.read_csv(performance_file)
        feature = performance_file.stem.replace("_perf", "")
        performance["feature"] = feature
        if "functions/" in str(performance_file):
            function = performance_file.parent.name
            performance["function"] = function
        else:
            performance["function"] = "None"
        performances.append(performance)
    performance = pd.concat(performances, ignore_index=True)

    plot_df = performance.copy()

    feature_names_sel = {
        k: v
        for k, v in feature_names.items()
        if k in plot_df["feature"].unique()
    }
    plot_df["feature"] = plot_df["feature"].replace(feature_names_sel)
    plot_df["feature"] = pd.Categorical(
        plot_df["feature"],
        categories=list(feature_names_sel.values()),
        ordered=True,
    )

    function_names_sel = {
        k: v
        for k, v in function_names.items()
        if k in plot_df["function"].unique()
    }
    plot_df["function"] = plot_df["function"].replace(function_names_sel)
    plot_df["function"] = pd.Categorical(
        plot_df["function"],
        categories=list(function_names_sel.values()),
        ordered=True,
    )

    plot_df_agg = plot_df.groupby(["feature", "function"])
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

        ggplt = pn.ggplot()
        ggplt += pn.stat_ecdf(
            data=plot_df,
            mapping=pn.aes(x=metric, color="function", group="function"),
        )
        ggplt += pn.geom_vline(
            data=plot_df_agg,
            mapping=pn.aes(
                xintercept=metric, color="function", group="function"
            ),
            linetype="dashed",
        )

        ggplt += pn.facet_wrap("~feature", ncol=1)
        ggplt += pn.scale_x_continuous(name=metric_name)
        ggplt += pn.scale_y_continuous(
            name="Cumulative probability", limits=(0, 1)
        )
        ggplt += pn.scale_color_discrete(name="Transfer function")
        ggplt += pn.coord_cartesian(xlim=metric_limits[metric])
        ggplt += pn.ggtitle("Performance")

        if len(plot_df["function"].unique()) <= 1:
            ggplt += pn.guides(color=False)

        ggplt += pn.theme(
            panel_background=pn.element_blank(),
            panel_grid_major=pn.element_blank(),
            panel_grid_minor=pn.element_blank(),
            figure_size=(6, 10),
            legend_position="right",
            legend_direction="vertical",
        )
        ggplts.append(ggplt)

    plot_out = out_dir / "performance.pdf"
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)

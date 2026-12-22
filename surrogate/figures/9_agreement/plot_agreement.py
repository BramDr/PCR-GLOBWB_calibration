import pathlib as pl

import numpy as np
import pandas as pd
import plotnine as pn

from figures.utils.mapping import observation_names, parameter_short_names

save_dir = pl.Path("saves")
out_dir = pl.Path("saves")
dpi = 300

outputs = [
    ("mean", "evapotranspiration"),
    ("mean", "snow_water_equivalent_active"),
    ("std", "total_water_thickness_anomaly"),
    ("std", "upper_storage_anomaly"),
]
parameters = [
    "arnoBeta",
    "baseflow_exponent",
    "degreeDayFactor",
    "KSat1",
    "KSat2",
    "poreSizeBeta1",
    "poreSizeBeta2",
    "manningsN",
    "recessionCoeff",
]

heatmaps = {
    "pearson_r": ("Correlation coefficient", (-1.0, 1.0)),
    "sign_agreement": ("Sign agreement", (0.0, 1.0)),
}


def output_name(agg, feature):
    return f"{observation_names[feature]} ({agg})"


output_names = [output_name(agg, feature) for agg, feature in outputs]
parameter_names = [parameter_short_names[p] for p in parameters]

metrics_file = save_dir / "metrics_parameter.csv"
metrics = pd.read_csv(metrics_file)
metrics = metrics.loc[[k in outputs for k in zip(metrics["agg"], metrics["feature"])]]

metrics["parameter_lab"] = pd.Categorical(
    metrics["parameter"].map(parameter_short_names),
    categories=parameter_names,
    ordered=True,
)
metrics["feature_lab"] = pd.Categorical(
    [
        f"{observation_names[feature]} ({agg})"
        for agg, feature in zip(metrics["agg"], metrics["feature"])
    ],
    categories=list(reversed(output_names)),
    ordered=True,
)

for metric_name, (metric_label, limits) in heatmaps.items():
    plot_df = metrics.copy()
    plot_df["value"] = plot_df[metric_name]
    plot_df["label"] = plot_df["value"].map(lambda v: f"{v:.2f}")

    ggplt = pn.ggplot(data=plot_df)
    ggplt += pn.geom_tile(
        mapping=pn.aes(x="parameter_lab", y="feature_lab", fill="value"),
        color="white",
        size=1,
    )
    ggplt += pn.geom_text(
        mapping=pn.aes(
            x="parameter_lab",
            y="feature_lab",
            label="label",
        ),
        size=8,
    )
    ggplt += pn.scale_fill_distiller(
        type="div", palette="RdBu", direction=1, limits=limits
    )
    ggplt += pn.scale_color_identity()
    ggplt += pn.scale_x_discrete(name="")
    ggplt += pn.scale_y_discrete(name="")
    ggplt += pn.labs(fill=metric_label)
    ggplt += pn.ggtitle(f"{metric_label} of finite differences")
    ggplt += pn.theme(
        panel_background=pn.element_blank(),
        panel_grid_major=pn.element_blank(),
        panel_grid_minor=pn.element_blank(),
        axis_ticks_major=pn.element_blank(),
        axis_text_x=pn.element_text(rotation=45, hjust=1),
        figure_size=(9, 4),
    )

    plot_out = out_dir / f"heatmap_{metric_name}.pdf"
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    ggplt.save(filename=plot_out, dpi=dpi, verbose=False)
    print(f"saved: {plot_out}")

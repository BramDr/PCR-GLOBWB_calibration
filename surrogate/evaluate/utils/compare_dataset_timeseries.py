import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_timeseries(
    data_dirs: dict[str, pl.Path],
    out_dir: pl.Path,
    spinup: int = 0,
    statistics: list[str] = ["mean", "median"],
    feature_mappings: dict[str, dict[str, str]] | None = None,
    force_output: bool = True,
):

    plot_out = out_dir.parent / (out_dir.stem + "_comp_ts.pdf")
    if plot_out.exists() and not force_output:
        print(f"exists, skipping")
        return

    ggplts = []

    template_data_dir = next(iter(data_dirs.values()))
    features = [
        f.name.replace("_ts.csv", "")
        for f in template_data_dir.rglob("*_ts.csv")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_dfs = []
        for data_type, data_dir in data_dirs.items():

            mapped_feature = feature
            if feature_mappings is not None:
                if data_type in feature_mappings:
                    mapped_feature = feature_mappings[data_type].get(
                        feature, feature
                    )

            plot_file = data_dir / f"{mapped_feature}_ts.csv"
            plot_df = pd.read_csv(plot_file, parse_dates=["date"])
            plot_df["type"] = data_type
            plot_dfs.append(plot_df)
        plot_df = pd.concat(plot_dfs)

        assert not plot_df.isna().values.any(), "plot_df has NaN values"

        min_date = plot_df["date"].min()
        spinup_date = min_date + pd.Timedelta(days=spinup)
        plot_df = plot_df[plot_df["date"] >= spinup_date]

        plot_dfs = []
        if "median" in statistics:
            median_df = plot_df[["date", "median", "q25", "q75", "type"]]
            median_df = median_df.rename(
                columns={
                    "median": "y",
                    "q25": "ymin",
                    "q75": "ymax",
                }
            )
            median_df["facet_type"] = "median"
            plot_dfs.append(median_df)
        if "mean" in statistics:
            mean_df = plot_df[["date", "mean", "std", "type"]]
            mean_df = mean_df.rename(
                columns={
                    "mean": "y",
                    "std": "ymax",
                }
            )
            mean_df["ymin"] = 0
            mean_df["facet_type"] = "mean"
            plot_dfs.append(mean_df)
        plot_df = pd.concat(plot_dfs)
        nfacets = plot_df["facet_type"].nunique()

        ggplt = pn.ggplot(data=plot_df)
        ggplt += pn.geom_ribbon(
            mapping=pn.aes(
                x="date", ymin="ymin", ymax="ymax", group="type", fill="type"
            ),
            alpha=0.25,
        )
        ggplt += pn.geom_line(
            mapping=pn.aes(x="date", y="y", group="type", color="type"),
        )
        ggplt += pn.scale_x_date(name="date")
        ggplt += pn.scale_y_continuous(name="value")
        ggplt += pn.scale_fill_discrete(name="type")
        ggplt += pn.scale_color_discrete(name="type")
        ggplt += pn.facet_grid(
            "facet_type ~ .",
            scales="free_y",
        )
        ggplt += pn.ggtitle(f"{feature}")
        ggplt += pn.theme(
            panel_background=pn.element_blank(),
            panel_grid_major=pn.element_blank(),
            panel_grid_minor=pn.element_blank(),
            figure_size=(6.4, 4.8 * nfacets / 2),
        )
        ggplts.append(ggplt)

    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)

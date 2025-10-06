from typing import Literal
import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_timeseries(
    save_dir: pl.Path,
    save_type: str,
    other_dir: pl.Path,
    other_type: str,
    out_dir: pl.Path,
    spinup: int = 0,
    statistics: list[str] = ["mean", "median"],
) -> None:

    ggplts = []

    features = [
        f.name.replace("_ts.csv", "") for f in save_dir.rglob("*_ts.csv")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_file = save_dir / f"{feature}_ts.csv"
        save_plot_df = pd.read_csv(plot_file, parse_dates=["date"])
        save_plot_df["type"] = save_type

        plot_file = other_dir / f"{feature}_ts.csv"
        other_plot_df = pd.read_csv(plot_file, parse_dates=["date"])
        other_plot_df["type"] = other_type

        plot_df = pd.concat([save_plot_df, other_plot_df])

        assert not plot_df.isna().values.any()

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
        ggplt += pn.scale_y_continuous(name=f"value")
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

    plot_out = out_dir.parent / (out_dir.stem + "_compare_ts.pdf")
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)

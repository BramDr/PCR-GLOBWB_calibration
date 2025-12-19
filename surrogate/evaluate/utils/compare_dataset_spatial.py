import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_spatial(
    save_dir: pl.Path,
    save_type: str,
    other_dir: pl.Path,
    other_type: str,
    out_dir: pl.Path,
    statistics: list[str] = ["mean", "median"],
):

    ggplts = []

    features = [
        f.name.replace("_sp.csv", "") for f in save_dir.rglob("*_sp.csv")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_file = save_dir / f"{feature}_sp.csv"
        save_plot_df = pd.read_csv(plot_file)
        save_plot_df["type"] = save_type

        plot_file = other_dir / f"{feature}_sp.csv"
        other_plot_df = pd.read_csv(plot_file)
        other_plot_df["type"] = other_type

        plot_df = pd.concat([save_plot_df, other_plot_df])

        assert not plot_df.isna().values.any(), "plot_df has NaN values"

        names = [None]
        if "name" in plot_df.columns:
            names = plot_df["name"].unique()

        for name in names:
            if name is not None:
                name_plot_df = plot_df[plot_df["name"] == name]
            else:
                name_plot_df = plot_df

            name_plot_dfs = {}
            for stat in statistics:
                stat_df = name_plot_df[["lat", "lon", "type", stat]]
                stat_df = stat_df.set_index(["lat", "lon", "type"])
                stat_df = stat_df.rename(
                    columns={
                        stat: "y",
                    }
                )
                name_plot_dfs[stat] = stat_df

            name_plot_df = pd.concat(
                name_plot_dfs, names=["statistic"]
            ).reset_index()
            nstatistics = name_plot_df["statistic"].nunique()
            ntypes = name_plot_df["type"].nunique()

            fill_limits = (
                name_plot_df.loc[name_plot_df["type"] == other_type][
                    "y"
                ].quantile(0.02),
                name_plot_df[name_plot_df["type"] == other_type]["y"].quantile(
                    0.98
                ),
            )

            ggplt = pn.ggplot(data=name_plot_df)
            ggplt += pn.geom_raster(
                mapping=pn.aes(x="lon", y="lat", fill="y"),
                interpolation="None",
            )
            ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
            ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
            ggplt += pn.scale_fill_continuous(limits=fill_limits)
            ggplt += pn.facet_grid("statistic ~ type")
            if name is None:
                ggplt += pn.ggtitle(f"{feature}")
            else:
                ggplt += pn.ggtitle(f"{name}")
            ggplt += pn.theme(
                panel_background=pn.element_blank(),
                panel_grid_major=pn.element_blank(),
                panel_grid_minor=pn.element_blank(),
                figure_size=(6.4 * ntypes, 4.8 * nstatistics),
            )
            ggplts.append(ggplt)

        if names[0] is not None:
            plot_out = out_dir.parent / (
                out_dir.stem + "_" + feature + "_sp.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            pn.save_as_pdf_pages(ggplts, plot_out)
            ggplts = []

    if len(ggplts) > 0:
        plot_out = out_dir.parent / (out_dir.stem + "_comp_sp.pdf")
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        pn.save_as_pdf_pages(ggplts, plot_out)

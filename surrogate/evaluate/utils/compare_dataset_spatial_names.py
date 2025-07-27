import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_spatial_names(
    save_dir: pl.Path,
    save_type: str,
    other_dir: pl.Path,
    other_type: str,
    out_dir: pl.Path,
    statistics: list[str] = ["mean", "median"],
) -> None:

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

        fill_limits = (
            other_plot_df["mean"].quantile(0.01),
            other_plot_df["mean"].quantile(0.99),
        )

        plot_df = pd.concat([save_plot_df, other_plot_df])

        assert not plot_df.isna().values.any()

        ggplts = []

        names = plot_df["name"].unique()
        for name in names:
            name_plot_df = plot_df[plot_df["name"] == name].copy()
            if save_type not in name_plot_df["type"].unique():
                continue

            name_plot_dfs = []
            if "median" in statistics:
                median_df = name_plot_df[["lat", "lon", "median", "type"]]
                median_df = median_df.rename(
                    columns={
                        "median": "y",
                    }
                )
                median_df["facet_type"] = "median"
                name_plot_dfs.append(median_df)
            if "mean" in statistics:
                mean_df = name_plot_df[["lat", "lon", "mean", "type"]]
                mean_df = mean_df.rename(
                    columns={
                        "mean": "y",
                    }
                )
                mean_df["facet_type"] = "mean"
                name_plot_dfs.append(mean_df)
            name_plot_df = pd.concat(name_plot_dfs)
            nfacets = name_plot_df["facet_type"].nunique()
            ntypes = name_plot_df["type"].nunique()

            ggplt = pn.ggplot(data=name_plot_df)
            ggplt += pn.geom_raster(
                mapping=pn.aes(x="lon", y="lat", fill="y"),
                interpolation="None",
            )
            ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
            ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
            ggplt += pn.scale_fill_continuous(limits=fill_limits)
            ggplt += pn.facet_grid("type ~ facet_type")
            ggplt += pn.ggtitle(f"{name}")
            ggplt += pn.theme(
                panel_background=pn.element_blank(),
                panel_grid_major=pn.element_blank(),
                panel_grid_minor=pn.element_blank(),
                figure_size=(6.4 * nfacets, 4.8 * ntypes),
            )
            ggplts.append(ggplt)

        plot_out = out_dir.parent / (
            out_dir.stem + "_" + feature + "_compare_sp.pdf"
        )
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        pn.save_as_pdf_pages(ggplts, plot_out)

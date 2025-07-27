import pathlib as pl
import plotnine as pn
import pandas as pd


def plot_dataset_spatial_names(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    feature_patterns: list[str] | None = None,
    statistics: list[str] = ["mean", "median"],
) -> None:

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # data_dataset_dir = data_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        features = [
            f.name.replace("_sp.csv", "")
            for f in save_dataset_dir.rglob("*_sp.csv")
        ]
        features = sorted(features)

        feature = features[0]
        for feature in features:

            if feature_patterns is not None:
                skip = True
                for feature_pattern in feature_patterns:
                    if feature_pattern in feature:
                        skip = False
                        break
                if skip:
                    continue

            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_sp.csv"
            plot_df = pd.read_csv(plot_file)

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            ggplts = []

            names = plot_df["name"].unique()
            for name in names:
                name_plot_df = plot_df[plot_df["name"] == name]

                name_plot_dfs = []
                if "median" in statistics:
                    median_df = name_plot_df[["lat", "lon", "median"]]
                    median_df = median_df.rename(
                        columns={
                            "median": "y",
                        }
                    )
                    median_df["facet_type"] = "median"
                    name_plot_dfs.append(median_df)
                if "mean" in statistics:
                    mean_df = name_plot_df[["lat", "lon", "mean"]]
                    mean_df = mean_df.rename(
                        columns={
                            "mean": "y",
                        }
                    )
                    mean_df["facet_type"] = "mean"
                    name_plot_dfs.append(mean_df)

                name_plot_df = pd.concat(name_plot_dfs)
                nfacets = name_plot_df["facet_type"].nunique()

                ggplt = pn.ggplot(data=name_plot_df)
                ggplt += pn.geom_raster(
                    mapping=pn.aes(x="lon", y="lat", fill="y"),
                    interpolation="None",
                )
                ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
                ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
                ggplt += pn.facet_grid(". ~ facet_type")
                ggplt += pn.ggtitle(f"{name}")
                ggplt += pn.theme(
                    panel_background=pn.element_blank(),
                    panel_grid_major=pn.element_blank(),
                    panel_grid_minor=pn.element_blank(),
                    figure_size=(6.4 * nfacets, 4.8),
                )
                ggplts.append(ggplt)

            plot_out = out_dataset_dir.parent / (
                out_dataset_dir.stem + "_" + feature + "_sp.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            pn.save_as_pdf_pages(ggplts, plot_out)

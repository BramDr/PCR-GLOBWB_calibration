import pathlib as pl
import plotnine as pn
import pandas as pd


def plot_dataset_spatial(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    statistics: list[str] = ["mean", "median"],
    force_output: bool = True,
):

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        ggplts = []

        feature_files = save_dataset_dir.rglob("*_sp.npz")
        feature_files = sorted(
            [f for f in feature_files if not f.is_symlink()]
        )

        features = [f.stem.replace("_sp", "") for f in feature_files]
        features = sorted(features)

        if len(features) == 0:
            continue

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_sp.csv"
            plot_df = pd.read_csv(plot_file)

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            names = [None]
            if "name" in plot_df.columns:
                names = plot_df["name"].unique()

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_sp.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue
            else:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_sp.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue

            for name in names:
                if name is not None:
                    name_plot_df = plot_df[plot_df["name"] == name]
                else:
                    name_plot_df = plot_df

                name_plot_dfs = {}
                for stat in statistics:
                    stat_df = name_plot_df[["lat", "lon", stat]]
                    stat_df = stat_df.set_index(["lat", "lon"])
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

                fill_limits = (
                    name_plot_df["y"].quantile(0.02),
                    name_plot_df["y"].quantile(0.98),
                )

                ggplt = pn.ggplot(data=name_plot_df)
                ggplt += pn.geom_raster(
                    mapping=pn.aes(x="lon", y="lat", fill="y"),
                    interpolation="None",
                )
                ggplt += pn.scale_x_continuous(name="longitude (degrees east)")
                ggplt += pn.scale_y_continuous(name="latitude (degrees north)")
                ggplt += pn.scale_fill_continuous(limits=fill_limits)
                ggplt += pn.facet_grid("statistic ~ .")
                if name is None:
                    ggplt += pn.ggtitle(f"{feature}")
                else:
                    ggplt += pn.ggtitle(f"{name}")
                ggplt += pn.theme(
                    panel_background=pn.element_blank(),
                    panel_grid_major=pn.element_blank(),
                    panel_grid_minor=pn.element_blank(),
                    figure_size=(6.4, 4.8 * nstatistics),
                )
                ggplts.append(ggplt)

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_sp.pdf"
                )
                plot_out.parent.mkdir(parents=True, exist_ok=True)
                pn.save_as_pdf_pages(ggplts, plot_out)
                ggplts = []

        if len(ggplts) > 0:
            plot_out = out_dataset_dir.parent / (
                out_dataset_dir.stem + "_sp.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            pn.save_as_pdf_pages(ggplts, plot_out)

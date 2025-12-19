from typing import Literal
import pathlib as pl
import plotnine as pn
import pandas as pd


def plot_dataset_timeseries(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    spinup: int = 0,
    statistics: dict[str, tuple[str, ...]] = {
        "mean": ("std",),
        "median": ("q25", "q75"),
    },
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

        feature_files = save_dataset_dir.rglob("*_ts.npz")
        feature_files = sorted(
            [f for f in feature_files if not f.is_symlink()]
        )

        features = [f.stem.replace("_ts", "") for f in feature_files]
        features = sorted(features)

        if len(features) == 0:
            continue

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_ts.csv"
            plot_df = pd.read_csv(plot_file, parse_dates=["date"])

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            min_date = plot_df["date"].min()
            spinup_date = min_date + pd.Timedelta(days=spinup)
            plot_df = plot_df[plot_df["date"] >= spinup_date]

            names = [None]
            if "name" in plot_df.columns:
                names = plot_df["name"].unique()

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_ts.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue
            else:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_ts.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue

            for name in names:
                if name is not None:
                    name_plot_df = plot_df[plot_df["name"] == name]
                else:
                    name_plot_df = plot_df

                name_plot_dfs = []
                for stat, limits in statistics.items():
                    stat_df = name_plot_df[["date", stat, *limits]]
                    stat_df = stat_df.set_index("date")
                    stat_df = stat_df.rename(
                        columns={
                            stat: "y",
                            limits[-1]: "ymax",
                        }
                    )
                    if len(limits) > 1:
                        stat_df = stat_df.rename(
                            columns={
                                limits[0]: "ymin",
                            }
                        )
                    else:
                        stat_df["ymin"] = 0
                    stat_df["facet_type"] = stat
                    name_plot_dfs.append(stat_df)

                name_plot_df = pd.concat(
                    name_plot_dfs, names=["facet_type"]
                ).reset_index()
                nfacets = name_plot_df["facet_type"].nunique()

                ggplt = pn.ggplot(data=name_plot_df)
                ggplt += pn.geom_ribbon(
                    mapping=pn.aes(
                        x="date", ymin="ymin", ymax="ymax", group=1
                    ),
                    alpha=0.25,
                )
                ggplt += pn.geom_line(
                    mapping=pn.aes(x="date", y="y", group=1),
                )
                ggplt += pn.scale_x_date(name="date")
                ggplt += pn.scale_y_continuous(name="value")
                ggplt += pn.facet_grid(
                    "facet_type ~ .",
                    scales="free_y",
                )
                if name is None:
                    ggplt += pn.ggtitle(f"{feature}")
                else:
                    ggplt += pn.ggtitle(f"{name}")
                ggplt += pn.theme(
                    panel_background=pn.element_blank(),
                    panel_grid_major=pn.element_blank(),
                    panel_grid_minor=pn.element_blank(),
                    figure_size=(6.4, 4.8 * nfacets / 2),
                )
                ggplts.append(ggplt)

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_ts.pdf"
                )
                plot_out.parent.mkdir(parents=True, exist_ok=True)
                pn.save_as_pdf_pages(ggplts, plot_out)
                ggplts = []

        if len(ggplts) > 0:
            plot_out = out_dataset_dir.parent / (
                out_dataset_dir.stem + "_ts.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            pn.save_as_pdf_pages(ggplts, plot_out)

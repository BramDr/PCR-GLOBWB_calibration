from typing import Literal
import pathlib as pl
import plotnine as pn
import pandas as pd


def plot_dataset_timeseries(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    spinup: int = 0,
    statistics: list[str] = ["mean", "median"],
) -> None:

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # data_dataset_dir = data_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        ggplts = []

        features = [
            f.stem.replace("_ts", "")
            for f in save_dataset_dir.rglob("*_ts.csv")
        ]
        features = sorted(features)

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_ts.csv"
            plot_df = pd.read_csv(plot_file, parse_dates=["date"])

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            min_date = plot_df["date"].min()
            spinup_date = min_date + pd.Timedelta(days=spinup)
            plot_df = plot_df[plot_df["date"] >= spinup_date]

            plot_dfs = []
            if "median" in statistics:
                median_df = plot_df[["date", "median", "q25", "q75"]]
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
                mean_df = plot_df[["date", "mean", "std"]]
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
                mapping=pn.aes(x="date", ymin="ymin", ymax="ymax", group=1),
                alpha=0.25,
            )
            ggplt += pn.geom_line(
                mapping=pn.aes(x="date", y="y", group=1),
            )
            ggplt += pn.scale_x_date(name="date")
            ggplt += pn.scale_y_continuous(name=f"value")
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

        plot_out = out_dataset_dir.parent / (out_dataset_dir.stem + "_ts.pdf")
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        pn.save_as_pdf_pages(ggplts, plot_out)

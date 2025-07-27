import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_histogram(
    save_dir: pl.Path,
    save_type: str,
    other_dir: pl.Path,
    other_type: str,
    out_dir: pl.Path,
) -> None:

    ggplts = []

    features = [
        f.name.replace("_hi.csv", "") for f in save_dir.rglob("*_hi.csv")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_file = save_dir / f"{feature}_hi.csv"
        save_plot_df = pd.read_csv(plot_file)
        save_plot_df["type"] = save_type

        plot_file = other_dir / f"{feature}_hi.csv"
        other_plot_df = pd.read_csv(plot_file)
        other_plot_df["type"] = other_type

        plot_df = pd.concat([save_plot_df, other_plot_df])

        assert not plot_df.isna().values.any()

        ggplt = pn.ggplot()
        ggplt += pn.geom_histogram(
            data=plot_df,
            mapping=pn.aes(
                x="value",
                y=pn.after_stat("width*density"),
                group="type",
                fill="type",
            ),
            bins=32,
            alpha=0.25,
        )
        ggplt += pn.scale_y_log10(name="proportion (-)")
        ggplt += pn.scale_fill_discrete(name="type")
        ggplt += pn.ggtitle(f"{feature}")
        ggplt += pn.theme(
            panel_background=pn.element_blank(),
            panel_grid_major=pn.element_blank(),
            panel_grid_minor=pn.element_blank(),
        )
        ggplts.append(ggplt)

    plot_out = out_dir.parent / (out_dir.stem + "_compare_hi.pdf")
    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)

import pathlib as pl
import plotnine as pn
import pandas as pd


def plot_dataset_historgram(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    subdir: str | None = None,
) -> None:

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # data_dataset_dir = data_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)

        if subdir is not None:
            dataset_dir = dataset_dir / subdir

        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        ggplts = []

        features = [
            f.name.replace("_hi.csv", "")
            for f in save_dataset_dir.rglob("*_hi.csv")
        ]
        features = sorted(features)

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_hi.csv"
            plot_df = pd.read_csv(plot_file)

            assert not plot_df.isna().values.any(), "plot_df has NaN values"

            ggplt = pn.ggplot()
            ggplt += pn.geom_histogram(
                data=plot_df,
                mapping=pn.aes(x="value", y=pn.after_stat("width*density")),
                bins=32,
            )
            ggplt += pn.scale_y_log10(name="proportion (-)")
            ggplt += pn.ggtitle(f"{feature}")
            ggplt += pn.theme(
                panel_background=pn.element_blank(),
                panel_grid_major=pn.element_blank(),
                panel_grid_minor=pn.element_blank(),
            )
            ggplts.append(ggplt)

        plot_out = out_dataset_dir.parent / (out_dataset_dir.stem + "_hi.pdf")
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        pn.save_as_pdf_pages(ggplts, plot_out)

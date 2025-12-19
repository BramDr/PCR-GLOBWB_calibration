import pathlib as pl
import plotnine as pn
import pandas as pd


def compare_dataset_histogram(
    data_dirs: dict[str, pl.Path],
    out_dir: pl.Path,
    feature_mappings: dict[str, dict[str, str]] | None = None,
    log_y_scale: bool = False,
    force_output: bool = True,
):

    plot_out = out_dir.parent / (out_dir.stem + "_comp_hi.pdf")
    if plot_out.exists() and not force_output:
        print(f"exists, skipping")
        return

    ggplts = []

    template_data_dir = next(iter(data_dirs.values()))
    features = [
        f.name.replace("_hi.csv", "")
        for f in template_data_dir.rglob("*_hi.csv")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_dfs = {}
        for data_type, data_dir in data_dirs.items():

            mapped_feature = feature
            if feature_mappings is not None:
                if data_type in feature_mappings:
                    mapped_feature = feature_mappings[data_type].get(
                        feature, feature
                    )

            plot_file = data_dir / f"{mapped_feature}_hi.csv"
            plot_df = pd.read_csv(plot_file)
            plot_df["type"] = data_type
            plot_dfs[data_type] = plot_df
        plot_df = pd.concat(plot_dfs.values())

        assert not plot_df.isna().values.any(), "plot_df has NaN values"

        ggplt = pn.ggplot()
        for data_type, plot_df in plot_dfs.items():
            ggplt += pn.geom_histogram(
                data=plot_df,
                mapping=pn.aes(
                    x="value",
                    y=pn.after_stat("width*density"),
                    fill="type",
                ),
                bins=64,
                alpha=0.5,
            )
        if log_y_scale:
            ggplt += pn.scale_y_log10(name="proportion (-)")
        else:
            ggplt += pn.scale_y_continuous(name="proportion (-)")
        ggplt += pn.scale_fill_discrete(name="type")
        ggplt += pn.ggtitle(f"{feature}")
        ggplt += pn.theme(
            panel_background=pn.element_blank(),
            panel_grid_major=pn.element_blank(),
            panel_grid_minor=pn.element_blank(),
        )
        ggplts.append(ggplt)

    plot_out.parent.mkdir(parents=True, exist_ok=True)
    pn.save_as_pdf_pages(ggplts, plot_out)

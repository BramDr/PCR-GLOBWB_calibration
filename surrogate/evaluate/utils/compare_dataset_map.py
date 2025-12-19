import pathlib as pl
import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf


def compare_dataset_map(
    save_dir: pl.Path,
    save_type: str,
    other_dir: pl.Path,
    other_type: str,
    out_dir: pl.Path,
    dpi: int = 300,
):

    plts = []

    features = [
        f.name.replace("_map.npz", "") for f in save_dir.rglob("*_map.npz")
    ]
    features = sorted(features)

    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        plot_file = save_dir / f"{feature}_map.npz"
        names = [None]
        with np.load(plot_file) as data:
            if "names" in data:
                names = data["names"]

        for name in names:

            plot_file = save_dir / f"{feature}_map.npz"
            with np.load(plot_file) as data:
                if name is not None:
                    save_plot_array = data[f"{name}_data"]
                    lats = data[f"{name}_lats"]
                    lons = data[f"{name}_lons"]
                else:
                    save_plot_array = data["data"]
                    lats = data["lats"]
                    lons = data["lons"]

            plot_file = other_dir / f"{feature}_map.npz"
            with np.load(plot_file) as data:
                if name is not None:
                    other_plot_array = data[f"{name}_data"]
                    lats = data[f"{name}_lats"]
                    lons = data[f"{name}_lons"]
                else:
                    other_plot_array = data["data"]
                    lats = data["lats"]
                    lons = data["lons"]

            norm = mpl.colors.Normalize(
                vmin=np.nanquantile(other_plot_array, 0.02),
                vmax=np.nanquantile(other_plot_array, 0.98),
            )

            lon_size_fraction = len(lats) / len(lons)
            lat_size_fraction = len(lons) / len(lats)
            sizes = (15, 10 * lon_size_fraction)
            if lon_size_fraction > 1:
                sizes = (15 * lat_size_fraction, 10)

            fig, axes = plt.subplots(
                1,
                2,
                figsize=sizes,
                constrained_layout=True,
            )

            ax = axes[0]
            im = ax.imshow(
                save_plot_array,
                norm=norm,
                extent=(lons[0], lons[-1], lats[-1], lats[0]),
                origin="upper",
                cmap="viridis",
            )
            ax.tick_params(axis="both", which="major", labelsize="small")
            ax.tick_params(axis="both", which="minor", labelsize="small")
            ax.set_title(save_type, fontsize="small")

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)

            ax = axes[1]
            im = ax.imshow(
                other_plot_array,
                norm=norm,
                extent=(lons[0], lons[-1], lats[-1], lats[0]),
                origin="upper",
                cmap="viridis",
            )
            ax.tick_params(axis="both", which="major", labelsize="small")
            ax.tick_params(axis="both", which="minor", labelsize="small")
            ax.set_title(other_type, fontsize="small")

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.get_yaxis().set_visible(False)

            cbar = fig.colorbar(
                im, ax=axes, orientation="vertical", fraction=0.2
            )

            if name is None:
                fig.suptitle(feature, fontweight="bold", fontsize="small")
            else:
                fig.suptitle(name, fontweight="bold", fontsize="small")
            fig.supxlabel("Longitude (degrees east)", fontsize="small")
            fig.supylabel("Latitude (degrees north)", fontsize="small")

            plts.append(fig)

        if names[0] is not None:
            plot_out = out_dir.parent / (
                out_dir.stem + "_" + feature + "_map.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            with pdf.PdfPages(plot_out) as f:
                for plt_fig in plts:
                    f.savefig(plt_fig, dpi=dpi)
                    plt.close(plt_fig)
            plts = []

    if len(plts) > 0:
        plot_out = out_dir.parent / (out_dir.stem + "_comp_map.pdf")
        plot_out.parent.mkdir(parents=True, exist_ok=True)
        with pdf.PdfPages(plot_out) as f:
            for plt_fig in plts:
                f.savefig(plt_fig, dpi=dpi)
                plt.close(plt_fig)

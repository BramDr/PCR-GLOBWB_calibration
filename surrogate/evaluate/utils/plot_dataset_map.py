import pathlib as pl
import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.backends.backend_pdf as pdf


def plot_dataset_map(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    dpi: int = 300,
    force_output: bool = True,
):

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    # save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        plts = []

        feature_files = save_dataset_dir.rglob("*_map.npz")
        feature_files = sorted(
            [f for f in feature_files if not f.is_symlink()]
        )

        features = [f.stem.replace("_map", "") for f in feature_files]
        features = sorted(features)

        if len(features) == 0:
            continue

        feature = features[0]
        for feature in features:
            print(f"feature: {feature}")

            plot_file = save_dataset_dir / f"{feature}_map.npz"
            names = [None]
            with np.load(plot_file) as data:
                if "names" in data:
                    names = data["names"]

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_map.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue
            else:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_map.pdf"
                )
                if plot_out.exists() and not force_output:
                    print("Exists, skipping")
                    continue

            for name in names:

                with np.load(plot_file) as data:
                    if name is not None:
                        plot_array = data[f"{name}_data"]
                        lats = data[f"{name}_lats"]
                        lons = data[f"{name}_lons"]
                    else:
                        plot_array = data["data"]
                        lats = data["lats"]
                        lons = data["lons"]

                lon_size_fraction = len(lats) / len(lons)
                lat_size_fraction = len(lons) / len(lats)
                sizes = (10, 10 * lon_size_fraction)
                if lon_size_fraction > 1:
                    sizes = (10 * lat_size_fraction, 10)

                norm = mpl.colors.Normalize(
                    vmin=np.nanquantile(plot_array, 0.02),
                    vmax=np.nanquantile(plot_array, 0.98),
                )

                fig, ax = plt.subplots(
                    1,
                    1,
                    figsize=sizes,
                    constrained_layout=True,
                )

                im = ax.imshow(
                    plot_array,
                    norm=norm,
                    extent=(lons[0], lons[-1], lats[-1], lats[0]),
                    origin="upper",
                    cmap="viridis",
                )
                ax.tick_params(axis="both", which="major", labelsize="small")
                ax.tick_params(axis="both", which="minor", labelsize="small")

                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                ax.spines["bottom"].set_visible(False)
                ax.spines["left"].set_visible(False)

                cbar = fig.colorbar(
                    im, ax=ax, orientation="vertical", fraction=0.2
                )

                if name is None:
                    fig.suptitle(feature, fontweight="bold", fontsize="small")
                else:
                    fig.suptitle(name, fontweight="bold", fontsize="small")
                fig.supxlabel("Longitude (degrees east)", fontsize="small")
                fig.supylabel("Latitude (degrees north)", fontsize="small")

                plts.append(fig)

            if names[0] is not None:
                plot_out = out_dataset_dir.parent / (
                    out_dataset_dir.stem + "_" + feature + "_map.pdf"
                )
                plot_out.parent.mkdir(parents=True, exist_ok=True)
                with pdf.PdfPages(plot_out) as f:
                    for plt_fig in plts:
                        f.savefig(plt_fig, dpi=dpi)
                        plt.close(plt_fig)
                plts = []

        if len(plts) > 0:
            plot_out = out_dataset_dir.parent / (
                out_dataset_dir.stem + "_map.pdf"
            )
            plot_out.parent.mkdir(parents=True, exist_ok=True)
            with pdf.PdfPages(plot_out) as f:
                for plt_fig in plts:
                    f.savefig(plt_fig, dpi=dpi)
                    plt.close(plt_fig)

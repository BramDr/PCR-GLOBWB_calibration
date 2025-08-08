import pathlib as pl


def _backup(
    feature: str,
    save_dir: pl.Path,
    bkp_dir: pl.Path,
):
    array_files = bkp_dir.rglob(f"{feature}.npz")
    array_files = sorted(array_files)
    if len(array_files) == 0:
        array_files = save_dir.rglob(f"{feature}.npz")
        array_files = sorted(array_files)
        for array_file in array_files:
            meta_file = array_file.parent / f"{array_file.stem}_meta.json"

            subdir = array_file.parent.relative_to(save_dir)

            array_out = bkp_dir / subdir / array_file.name
            array_out.parent.mkdir(parents=True, exist_ok=True)
            array_file.rename(array_out)

            meta_out = bkp_dir / subdir / meta_file.name
            meta_out.parent.mkdir(parents=True, exist_ok=True)
            meta_file.rename(meta_out)


def _unlink(
    feature: str,
    save_dir: pl.Path,
):
    array_files = save_dir.rglob(f"{feature}.npz")
    array_files = sorted(array_files)
    for array_file in array_files:
        meta_file = array_file.parent / f"{array_file.stem}_meta.json"

        array_file.unlink(missing_ok=True)
        meta_file.unlink(missing_ok=True)


def backup_data(
    save_dir: pl.Path,
    out_dir: pl.Path,
    dataset: str,
    additional_features: list[str] = [],
    patterns: list[str] | None = None,
    verbose: int = 1,
) -> None:

    save_dataset_dirs = save_dir.rglob(f"{dataset}/")
    save_dataset_dirs = sorted(save_dataset_dirs)

    if len(save_dataset_dirs) == 0:
        return

    save_dataset_dir = save_dataset_dirs[0]
    for save_dataset_dir in save_dataset_dirs:
        dataset_dir = save_dataset_dir.relative_to(save_dir)
        if patterns is not None:
            if not any(pattern in str(dataset_dir) for pattern in patterns):
                continue
        if verbose > 0:
            print(f"dataset_dir: {dataset_dir}")

        out_dataset_dir = out_dir / dataset_dir

        features = [f.stem for f in save_dataset_dir.rglob("*.npz")]
        features = sorted(set(features))

        flux_features = [f for f in features if f.endswith("_flux")]
        mean_features = [f for f in features if f.endswith("_mean")]

        features = flux_features + additional_features

        for feature in features:
            _backup(feature, save_dataset_dir, out_dataset_dir)
            _unlink(feature, save_dataset_dir)
        for feature in mean_features:
            _unlink(feature, save_dataset_dir)

import pathlib as pl
import sys

from utils.data.AMData import AMData

setup_dir = pl.Path("../../../setup/worldwide")
predict_dir = pl.Path("../../worldwide/surrogate")
out_dir = pl.Path(".")
subsets = ["train", "validate"]
dataset = "output"
perturbations_subdir = pl.Path("perturbations")
perturbation_factors = [0.1, 0.25, 0.5, 0.75, 0.9]

# Gather all dataset directories (one per save, subset and function)
dataset_dirs = []
save_dirs = predict_dir.rglob(f"saves/")
save_dirs = sorted(save_dirs)
for save_dir in save_dirs:
    for subset in subsets:
        subset_dir = save_dir / subset
        subset_dataset_dirs = subset_dir.rglob(f"{dataset}/")
        subset_dataset_dirs = sorted(subset_dataset_dirs)
        dataset_dirs.extend(subset_dataset_dirs)
print(f"dataset_dirs: {len(dataset_dirs)}")

# Optionally select a single dataset directory (e.g. a SLURM array task)
if sys.argv[0] == pl.Path(__file__).name and len(sys.argv) > 1:
    task_index = int(sys.argv[1])
    print(f"task_index: {task_index}")
    dataset_dirs = [dataset_dirs[task_index]]

dataset_dir = dataset_dirs[0]
for dataset_dir in dataset_dirs:
    dataset_relative = dataset_dir.relative_to(predict_dir)
    print(f"dataset_relative: {dataset_relative}")

    setup_dataset_dir = setup_dir / dataset_relative

    features = dataset_dir.rglob("*.npy")
    features = sorted(features)
    features = [f.stem for f in features]
    feature = features[0]
    for feature in features:
        print(f"feature: {feature}")

        all_exist = True
        for perturbation_factor in perturbation_factors:
            perturbation_relative = (
                dataset_relative.parent
                / perturbations_subdir
                / f"{perturbation_factor:.2f}"
                / dataset_relative.name
            )
            dataset_out = out_dir / perturbation_relative
            feature_out = dataset_out / f"{feature}.npy"
            if not feature_out.exists():
                all_exist = False
                break

        if all_exist:
            print("Already exists, skipping...")
            continue

        data = AMData().load(directories=[dataset_dir], features=[feature])
        print(data)
        array = data.array[..., 0]
        meta = data.meta
        del data

        data = AMData().load(
            directories=[setup_dataset_dir], features=[feature]
        )
        print(data)
        setup_array = data.array[..., 0]
        setup_meta = data.meta
        del data

        # Difference from the surrogate towards the process-based model, so
        # that factor 0 equals the surrogate prediction and factor 1 equals
        # the process-based model output
        array_diff = setup_array - array

        perturbation_factor = perturbation_factors[0]
        for perturbation_factor in perturbation_factors:
            print(f"perturbation_factor: {perturbation_factor}")

            perturbation_relative = (
                dataset_relative.parent
                / perturbations_subdir
                / f"{perturbation_factor:.2f}"
                / dataset_relative.name
            )
            dataset_out = out_dir / perturbation_relative
            feature_out = dataset_out / f"{feature}.npy"
            if feature_out.exists():
                print(f"Already exists: {feature_out}")
                continue

            perturbation_array = array + perturbation_factor * array_diff

            data = AMData(array=perturbation_array[..., None], meta=meta)

            # Save to a temporary directory and move the files into place
            # afterwards (array last), so that an existing array always
            # implies a complete save, even if the job is interrupted
            tmp_out = dataset_out.parent / f".tmp_{dataset_out.name}_{feature}"
            tmp_out.mkdir(parents=True, exist_ok=True)
            for file in tmp_out.iterdir():
                file.unlink()
            data.save(directory=tmp_out)
            del data

            dataset_out.mkdir(parents=True, exist_ok=True)
            tmp_files = sorted(tmp_out.iterdir(), key=lambda f: f.suffix == ".npy")
            for tmp_file in tmp_files:
                tmp_file.replace(dataset_out / tmp_file.name)
            tmp_out.rmdir()

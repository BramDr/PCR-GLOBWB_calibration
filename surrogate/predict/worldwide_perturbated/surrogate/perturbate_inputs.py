import pathlib as pl

from utils.data.AMData import AMData

setup_dir = pl.Path("../../../setup/worldwide")
predict_dir = pl.Path("../../worldwide/surrogate")
out_dir = pl.Path(".")
subsets = ["train", "validate", "test"]
dataset = "output"
perturbations_subdir = pl.Path("perturbations")
perturbation_factors = [0.1, 0.25, 0.5, 0.75, 0.9]

save_dirs = predict_dir.rglob(f"saves/")
save_dirs = sorted(save_dirs)
save_dir = save_dirs[0]
for save_dir in save_dirs:
    save_relative = save_dir.relative_to(predict_dir)
    print(f"save_relative: {save_relative}")

    subset = subsets[0]
    for subset in subsets:
        print(f"subset: {subset}")
        subset_dir = save_dir / subset
        dataset_dirs = subset_dir.rglob(f"{dataset}/")
        dataset_dirs = sorted(dataset_dirs)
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

                data = AMData().load(
                    directories=[dataset_dir], features=[feature]
                )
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

                array_diff = array - setup_array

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

                    perturbation_array = (
                        array + perturbation_factor * array_diff
                    )

                    data = AMData(
                        array=perturbation_array[..., None], meta=meta
                    )

                    dataset_out.mkdir(parents=True, exist_ok=True)
                    data.save(directory=dataset_out)

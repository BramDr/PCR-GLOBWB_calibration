import pathlib as pl
import sys

from nn.TransferModel import TransferModel
from utils.data.AMData import AMData
from predict.utils.BatchModelPredicter import BatchModelPredicter
from utils.load_data.load_tensors import load_tensors

perturbation_factors = [0.1, 0.25, 0.5, 0.75, 0.9]
if sys.argv[0] == pl.Path(__file__).name and len(sys.argv) > 1:
    selected_factor = perturbation_factors[int(sys.argv[1])]
    print(f"selected_factor: {selected_factor}")
    perturbation_factors = [selected_factor]


setup_dir = pl.Path("../../setup/worldwide/transfer/saves")
train_dir = pl.Path("../../train/exp3a_perturbed/saves")
out_dir = pl.Path("saves")
gpu = 0

sample_size = 256

# model_meta.pkl is written after state_dict.pt, so it marks a fully saved model
model_subdirs = train_dir.rglob("model_meta.pkl")
model_subdirs = sorted(model_subdirs)
model_subdirs = [d.parent for d in model_subdirs]
model_subdirs = [f.relative_to(train_dir) for f in model_subdirs]

# Only predict the selected perturbation factor(s), so parallel array tasks
# never write the same output files
perturbation_names = [f"{p:.2f}" for p in perturbation_factors]
model_subdirs = [d for d in model_subdirs if d.name in perturbation_names]
print(f"models: {len(model_subdirs)}")

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    if subset != "test":
        continue
    print(f"subset: {subset}")

    model_subdir = model_subdirs[0]
    for model_subdir in model_subdirs:
        print(f"model_subdir: {model_subdir}")

        # Load model
        train_model_dir = train_dir / model_subdir
        model = TransferModel.load(save_dir=train_model_dir, gpu=gpu)

        all_exist = True
        out_subset_dir = out_dir / subset
        out_model_dir = out_subset_dir / model_subdir
        out_dataset_dir = out_model_dir / "output"
        for feature in model.output_features:
            array_file = out_dataset_dir / f"{feature}.npy"
            meta_file = out_dataset_dir / f"{feature}_meta.json"
            if not array_file.exists() or not meta_file.exists():
                all_exist = False
                break
        if all_exist:
            print("exists, skipping")
            continue

        # Load x data
        x, x_meta = load_tensors(
            setup_dir=setup_dir,
            dataset="input",
            features=model.input_features,
            transformers=model.input_transformers,
            subsets=[subset],
        )
        x = x[subset]
        x_meta = x_meta[subset]

        # Setup predicter
        predicter = BatchModelPredicter(
            model=model,
            sample_size=sample_size,
            gpu=gpu,
        )

        # Predict
        ys = predicter.run(
            x=x,
            verbose=1,
        )
        y = ys["y"]
        y_meta = x_meta.copy()
        y_meta["features"] = model.output_features

        # Detransform y data
        for feature_index, transformer in enumerate(
            model.output_transformers.values()
        ):
            tensor = y[..., [feature_index]]
            tensor = transformer.detransform(data=tensor)
            y[..., [feature_index]] = tensor

        # Store
        out_subset_dir = out_dir / subset
        out_model_dir = out_subset_dir / model_subdir
        out_dataset_dir = out_model_dir / "output"

        data = AMData(meta=y_meta, array=y)
        data.save(directory=out_dataset_dir)

        # Delete
        del ys
        del y
        del y_meta
        del data

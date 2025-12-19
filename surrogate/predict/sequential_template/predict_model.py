import pathlib as pl

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SequentialModelPredicter import SequentialModelPredicter
from utils.load_data.load_tensors import load_tensors


setup_dir = pl.Path("../../setup/{setup_subdir}/saves")
train_dir = pl.Path("../../train/{train_subdir}/saves")
out_dir = pl.Path("saves")
gpu = 0

sample_size = 64
sequence_size = 256

# Load model
model = SurrogateModel.load(save_dir=train_dir, gpu=gpu)

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    if subset != "test":
        continue
    print(f"subset: {subset}")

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
    predicter = SequentialModelPredicter(
        model=model,
        sample_size=sample_size,
        sequence_size=sequence_size,
        gpu=gpu,
    )

    # Predict
    ys = predicter.run(x=x, verbose=2)
    y = ys["y"]
    hidden = ys["hidden"]
    cell = ys["cell"]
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
    out_dataset_dir = out_subset_dir / "output"

    data = AMData(meta=y_meta, array=y)
    data.save(directory=out_dataset_dir)

    # Delete
    del ys
    del y
    del hidden
    del cell
    del y_meta

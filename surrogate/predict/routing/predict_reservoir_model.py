import pathlib as pl

import torch

from nn.SurrogateModel import SurrogateModel
from utils.data.AMData import AMData
from predict.utils.SequentialModelPredicter import SequentialModelPredicter


setup_dir = pl.Path("../../setup/reservoir/saves")
train_dir = pl.Path("../../train/routing/saves")
out_dir = pl.Path("saves_reservoir")
gpu = 0

sample_size = 32
sequence_size = 256

subsets = [d.stem for d in setup_dir.iterdir() if d.is_dir()]
subsets = sorted(subsets)

subset = subsets[0]
for subset in subsets:
    print(f"subset: {subset}")

    # Load template model
    model = SurrogateModel.load(save_dir=train_dir, gpu=gpu)

    # Load x data
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    data = AMData().load(
        directories=[setup_dataset_dir], features=model.input_features
    )
    print(data)
    x = torch.from_numpy(data.array)
    x_meta = data.meta

    # Transform x data
    for feature_index, transformer in enumerate(
        model.input_transformers.values()
    ):
        tensor = x[..., [feature_index]]
        tensor = transformer.transform(data=tensor)
        x[..., [feature_index]] = tensor
    print(x.shape)

    # Load model
    model = SurrogateModel.load(save_dir=train_dir, gpu=gpu)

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

    if hidden is not None:
        hidden_out = out_dataset_dir / "hidden.pt"
        hidden_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(hidden, hidden_out)

    if cell is not None:
        cell_out = out_dataset_dir / "cell.pt"
        cell_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cell, cell_out)

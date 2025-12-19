import pathlib as pl
import pickle

import numpy.testing as npt

from utils.data.AMData import AMData


def check_dataset_transformers(
    setup_dir: pl.Path,
    save_dir: pl.Path,
    dataset: str,
    subset: str = "train",
    verbose: int = 1,
):

    transformer_files = save_dir.rglob("*_transformer.pkl")
    transformer_files = sorted(transformer_files)

    transformer_file = transformer_files[0]
    for transformer_file in transformer_files:
        sub_dir = transformer_file.parent.parent.relative_to(save_dir)
        if sub_dir.name != dataset:
            continue
        if verbose > 0:
            print(f"sub_dir: {sub_dir}")

        setup_subset_dir = setup_dir / subset
        setup_dataset_dir = setup_subset_dir / sub_dir

        feature = transformer_file.stem.replace("_transformer", "")

        with open(transformer_file, "rb") as f:
            transformer = pickle.load(f)

        data = AMData().load(
            directories=[setup_dataset_dir], features=[feature]
        )
        array = data.array.flatten()

        transformed_array = transformer.transform(data=array)
        detransformed_array = transformer.detransform(data=transformed_array)

        npt.assert_allclose(array, detransformed_array, rtol=1e-3, atol=1e-5)

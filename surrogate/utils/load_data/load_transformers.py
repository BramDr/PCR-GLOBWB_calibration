import pathlib as pl
from typing import Sequence

from utils.data.TData import TData
from nn.functional.ITransformer import ITransformer


def load_transformers(
    transform_dir: pl.Path,
    dataset: str,
    transformer_type: str,
    features: Sequence[str],
    functions_subdir: pl.Path = pl.Path("functions"),
    function: str | None = None,
) -> dict[str, ITransformer]:
    if function is None:
        functions_subdir = pl.Path(".")
        function = "."

    transform_functions_dir = transform_dir / functions_subdir
    transform_function_dir = transform_functions_dir / function
    transform_dataset_dir = transform_function_dir / dataset
    transform_transformer_dir = transform_dataset_dir / transformer_type
    transformers = TData().load(
        directory=transform_transformer_dir,
        features=features,
    )
    return transformers.transformers

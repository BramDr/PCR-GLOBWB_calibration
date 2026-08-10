import pathlib as pl
from typing import Sequence

import torch

from utils.data.AMData import AMData
from nn.functional.ITransformer import ITransformer


def load_tensors(
    setup_dir: pl.Path,
    dataset: str,
    features: Sequence[str],
    transformers: dict[str, ITransformer] | None = None,
    subsets: Sequence[str] = ["train", "validate"],
    functions_subdir: pl.Path = pl.Path("functions"),
    function: str | None = None,
    perturbations_subdir: pl.Path = pl.Path("perturbations"),
    perturbation: str | None = None,
    name: str | None = None,
    dates_slice: slice | None = None,
    samples_slice: slice | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    

    if function is None:
        functions_subdir = pl.Path(".")
        function = "."
    if perturbation is None:
        perturbations_subdir = pl.Path(".")
        perturbation = "."

    tensors = {}
    metas = {}
    for subset in subsets:
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_perturbations_dir = setup_function_dir / perturbations_subdir
        setup_perturbation_dir = setup_perturbations_dir / perturbation
        setup_dataset_dir = setup_perturbation_dir / dataset
        data = AMData().load(
            directories=[setup_dataset_dir],
            features=features,
            dates_slice=dates_slice,
            samples_slice=samples_slice,
            name=name,
        )
        print(data)
        tensor = torch.from_numpy(data.array)
        meta = data.meta.copy()

        if transformers is not None:
            for feature_index, transformer in enumerate(transformers.values()):
                tensor_feature = tensor[..., [feature_index]]
                tensor_feature = transformer.transform(data=tensor_feature)
                tensor[..., [feature_index]] = tensor_feature

        tensors[subset] = tensor
        metas[subset] = meta
    return tensors, metas

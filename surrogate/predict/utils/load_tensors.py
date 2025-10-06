import pathlib as pl
from typing import Sequence

import torch

from utils.data.AMData import AMData
from nn.functional.Transformer import Transformer


def load_tensors(
    setup_dir: pl.Path,
    dataset: str,
    features: Sequence[str],
    transformers: dict[str, Transformer] | None = None,
    subsets: Sequence[str] = ["train", "validate"],
    functions_subdir: pl.Path = pl.Path("functions"),
    function: str | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    if function is None:
        functions_subdir = pl.Path(".")
        function = "."

    tensors = {}
    metas = {}
    for subset in subsets:
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / dataset
        data = AMData().load(
            directories=[setup_dataset_dir], features=features, verbose=3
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

import pathlib as pl
from typing import Sequence


def load_directories(
    setup_dir: pl.Path,
    dataset: str,
    subsets: Sequence[str] = ["train", "validate"],
    functions_subdir: pl.Path = pl.Path("functions"),
    function: str | None = None,
) -> dict[str, pl.Path]:
    if function is None:
        functions_subdir = pl.Path(".")
        function = "."

    directories = {}
    for subset in subsets:
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / dataset
        directories[subset] = setup_dataset_dir
    return directories

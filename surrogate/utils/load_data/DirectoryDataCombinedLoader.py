import copy
import pathlib as pl
from typing import Sequence

from utils.load_data.IDataLoader import IDataLoader
from utils.data.AMData import AMData


class DirectoryDataCombinedLoader(IDataLoader):

    def __init__(
        self,
        directories: Sequence[pl.Path],
        features: Sequence[str],
        names: Sequence[str] | None = None,
        shuffle: bool = False,
        recursive: bool = False,
        samples_slices: Sequence[slice] | None = None,
        seed: int = 19920223,
    ):
        if names is None:
            names = [None]
        super().__init__(
            data_source=range(len(directories) * len(names)),
            shuffle=shuffle,
            seed=seed,
        )
        self.directories = directories
        self.features = features
        self.names = names
        self.recursive = recursive
        self.samples_slices = samples_slices

    def _next_item(self, index: int) -> AMData:
        directory_index = index // len(self.names)
        name_index = index % len(self.names)

        directory = self.directories[directory_index]

        name = None
        if self.names is not None:
            name = self.names[name_index]
        samples_slice = None
        if self.samples_slices is not None:
            samples_slice = self.samples_slices[name_index]

        data = AMData().load_combined(
            directories=[directory],
            combined_pattern="combined_",
            sort_features=self.features,
            name=name,
            recursive=self.recursive,
            samples_slice=samples_slice,
        )
        return data

    def __copy__(self):
        return DirectoryDataCombinedLoader(
            directories=copy.copy(self.directories),
            features=copy.copy(self.features),
            names=copy.copy(self.names),
            samples_slices=copy.copy(self.samples_slices),
            shuffle=self.shuffle,
            recursive=self.recursive,
            seed=self.seed,
        )

import copy
import pathlib as pl
from typing import Sequence

from utils.load_data.IDataLoader import IDataLoader
from utils.data.AMData import AMData


class DirectoryDataLoader(IDataLoader):

    def __init__(
        self,
        directories: Sequence[pl.Path],
        features: Sequence[str],
        names: Sequence[str] | None = None,
        shuffle: bool = False,
        recursive: bool = True,
        samples_slices: Sequence[slice] | None = None,
        seed: int = 19920223,
    ):
        nnames = 1
        if names is not None:
            nnames = len(names)
        nsamples_slices = 1
        if samples_slices is not None:
            nsamples_slices = len(samples_slices)

        super().__init__(
            data_source=range(len(directories) * nnames * nsamples_slices),
            shuffle=shuffle,
            seed=seed,
        )
        self.directories = directories
        self.features = features
        self.names = names
        self.recursive = recursive
        self.samples_slices = samples_slices

    def _next_item(self, index: int) -> AMData:

        name = None
        if self.names is not None:
            name = self.names[index]
        samples_slice = None
        if self.samples_slices is not None:
            samples_slice = self.samples_slices[index]

        data = AMData().load(
            directories=self.directories,
            features=self.features,
            name=name,
            recursive=self.recursive,
            samples_slice=samples_slice,
        )
        return data

    def __copy__(self):
        return DirectoryDataLoader(
            directories=copy.copy(self.directories),
            features=copy.copy(self.features),
            names=copy.copy(self.names),
            samples_slices=copy.copy(self.samples_slices),
            shuffle=self.shuffle,
            recursive=self.recursive,
            seed=self.seed,
        )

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
        recursive: bool = False,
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

    def _next_item(self, index: int) -> AMData:
        directory_index = index // len(self.names)
        name_index = index % len(self.names)
        directory = self.directories[directory_index]
        name = self.names[name_index]
        data = AMData().load(
            directories=[directory],
            features=self.features,
            name=name,
            recursive=self.recursive,
        )
        return data

    def __copy__(self):
        return DirectoryDataLoader(
            directories=copy.copy(self.directories),
            features=copy.copy(self.features),
            names=copy.copy(self.names),
            shuffle=self.shuffle,
            recursive=self.recursive,
            seed=self.seed,
        )

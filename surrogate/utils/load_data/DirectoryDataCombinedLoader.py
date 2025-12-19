import copy
import pathlib as pl
from typing import Sequence

from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.data.AMData import AMData


class DirectoryDataCombinedLoader(DirectoryDataLoader):

    def _next_item(self, index: int) -> AMData:

        name = None
        if self.names is not None:
            name = self.names[index]
        samples_slice = None
        if self.samples_slices is not None:
            samples_slice = self.samples_slices[index]

        data = AMData().load_combined(
            directories=self.directories,
            combined_pattern="combined_",
            sort_features=self.features,
            name=name,
            recursive=self.recursive,
            samples_slice=samples_slice,
        )
        return data

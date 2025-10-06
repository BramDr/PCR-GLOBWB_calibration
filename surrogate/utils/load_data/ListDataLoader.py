import copy

from utils.load_data.IDataLoader import IDataLoader
from utils.data.AMData import AMData


class ListDataLoader(IDataLoader):

    def __init__(
        self,
        list: list,
        shuffle: bool = False,
        seed: int = 19920223,
    ):
        super().__init__(
            data_source=range(len(list)),
            shuffle=shuffle,
            seed=seed,
        )
        self.list = list

    def _next_item(self, index: int) -> AMData:
        return self.list[index]

    def __copy__(self):
        return ListDataLoader(
            list=copy.copy(self.list),
            shuffle=self.shuffle,
            seed=self.seed,
        )

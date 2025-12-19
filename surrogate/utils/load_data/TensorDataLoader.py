import copy
from typing import Sequence
from typing import Iterable, Sized

import torch

from utils.load_data.IDataLoader import IDataLoader
from utils.data.AMData import AMData
from nn.functional.ITransformer import ITransformer


class TensorDataLoader(Iterable[torch.Tensor], Sized):

    def __init__(
        self,
        data_loader: IDataLoader,
        transformers: Sequence[ITransformer] | None = None,
    ):
        self.data_loader = data_loader
        self.transformers = transformers

        self.iter = None

    def __iter__(self) -> Iterable:
        self.iter = iter(self.data_loader)
        return self

    def __next__(self) -> torch.Tensor:
        assert self.iter is not None, "Uninitialized"

        try:
            data = next(self.iter)
        except StopIteration:
            self.iter = None
            raise StopIteration()

        item = self._next_item(data)
        return item

    def _next_item(self, data: AMData) -> torch.Tensor:
        tensor = torch.from_numpy(data.array)

        if self.transformers is not None:
            for feature_index, transformer in enumerate(self.transformers):
                feature_tensor = tensor[..., [feature_index]]
                feature_tensor = transformer.transform(data=feature_tensor)
                tensor[..., [feature_index]] = feature_tensor

        return tensor

    def __len__(self) -> int:
        return len(self.data_loader)

    def __copy__(self):
        return TensorDataLoader(
            data_loader=copy.copy(self.data_loader),
            transformers=copy.copy(self.transformers),
        )

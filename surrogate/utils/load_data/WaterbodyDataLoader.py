import copy
from typing import Sequence

import torch

from utils.types.WATERBODY_TYPES import WATERBODY_TYPES

from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.IDataLoader import IDataLoader
from utils.data.AMData import AMData
from nn.functional.ITransformer import ITransformer


class WaterbodyDataLoader(TensorDataLoader):

    def __init__(
        self,
        data_loader: IDataLoader,
        transformers: (
            dict[WATERBODY_TYPES, Sequence[ITransformer]] | None
        ) = None,
        waterbody_types: torch.Tensor | None = None,
    ):
        super().__init__(
            data_loader=data_loader,
            transformers=transformers[WATERBODY_TYPES.RIVER],
        )

        self.transformers = transformers
        self.waterbody_types = waterbody_types

    def _next_item(self, data: AMData) -> torch.Tensor:
        tensor = torch.from_numpy(data.array)

        if self.transformers is not None:
            for waterbody_type in WATERBODY_TYPES:
                selection = self.waterbody_types == waterbody_type.value
                transformers = self.transformers[waterbody_type]
                waterbody_tensor = tensor[..., selection, :]
                for feature_index, transformer in enumerate(transformers):
                    feature_tensor = waterbody_tensor[..., [feature_index]]
                    feature_tensor = transformer.transform(data=feature_tensor)
                    waterbody_tensor[..., [feature_index]] = feature_tensor
                tensor[..., selection, :] = waterbody_tensor

        return tensor

    def __copy__(self):
        return TensorDataLoader(
            data_loader=copy.copy(self.data_loader),
            transformers=copy.copy(self.transformers),
            waterbody_types=copy.copy(self.waterbody_types),
        )

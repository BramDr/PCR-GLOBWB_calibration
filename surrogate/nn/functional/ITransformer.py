from __future__ import annotations
from typing import Union
import abc

import torch
import numpy as np


class ITransformer(abc.ABC):
    def __init__(self):
        super(ITransformer, self).__init__()

        self.state = {}

    def fit(self, data: Union[np.ndarray, torch.Tensor]) -> ITransformer:
        raise NotImplementedError("transform not implemented")

    def _transform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        raise NotImplementedError("transform not implemented")

    def transform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.state == {}:
            self.fit(data=data)
        return self._transform(data=data)

    def detransform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        raise NotImplementedError("detransform not implemented")

    def __str__(self):
        string = "{}".format(type(self).__name__)
        return string

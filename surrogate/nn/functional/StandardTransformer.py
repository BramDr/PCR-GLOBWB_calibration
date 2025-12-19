from __future__ import annotations
from typing import Union
import warnings

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer


class StandardTransformer(ITransformer):
    def __init__(self):
        super(StandardTransformer, self).__init__()

        self.mean = None
        self.std = None
        self.valid = ModuleNotFoundError

    def fit(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> StandardTransformer:

        data = np.array(data)

        self.mean = np.mean(data)
        self.std = np.std(data)
        self.valid = self.std > 0

        self.state = {"mean": self.mean, "std": self.std, "valid": self.valid}

        return self

    def _transform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.mean is None or self.std is None or self.valid is None:
            raise ValueError("Transformer not fitted")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            if self.valid:
                output = (data - self.mean) / self.std
            else:
                output = data * 0

        return output

    def detransform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.mean is None or self.std is None or self.valid is None:
            raise ValueError("Transformer not fitted")

        output = data * self.std + self.mean

        return output

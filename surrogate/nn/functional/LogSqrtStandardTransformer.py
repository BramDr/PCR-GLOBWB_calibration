from __future__ import annotations
from functools import partial
from typing import Union

import torch
import numpy as np

from nn.functional.Transformer import Transformer
from nn.functional.StandardTransformer import StandardTransformer


class LogSqrtStandardTransformer(Transformer):
    def __init__(
        self,
        small: float = 1e-10,
        add_log: bool = False,
        log_10: bool = False,
        add_sqrt: bool = False,
    ) -> None:
        super(LogSqrtStandardTransformer, self).__init__()

        np_log_fn = np.log
        torch_log_fn = torch.log
        np_pow_fn = np.exp
        torch_pow_fn = torch.exp
        if log_10:
            np_log_fn = np.log10
            torch_log_fn = torch.log10
            np_pow_fn = partial(np.power, 10)
            torch_pow_fn = partial(torch.pow, 10)

        self.small = small
        self.total_min = None
        self.subtransformer = None

        self.add_sqrt = add_sqrt
        self.add_log = add_log
        self.np_log_fn = np_log_fn
        self.torch_log_fn = torch_log_fn
        self.np_pow_fn = np_pow_fn
        self.torch_pow_fn = torch_pow_fn

    def fit(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> LogSqrtStandardTransformer:

        data = np.array(data)

        self.total_min = np.min(data)
        data = data - self.total_min
        if self.add_sqrt:
            data = np.sqrt(data + self.small)
        if self.add_log:
            data = self.np_log_fn(data + self.small)

        self.subtransformer = StandardTransformer()
        self.subtransformer = self.subtransformer.fit(data=data)

        self.state = {
            "subtransformer": self.subtransformer,
            "total_min": self.total_min,
        }

        return self

    def _transform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.total_min is None or self.subtransformer is None:
            raise ValueError("Transformer not fitted")

        data = data - self.total_min
        data[data < 0] = 0

        if isinstance(data, torch.Tensor):
            if self.add_sqrt:
                data = torch.sqrt(data + self.small)
            if self.add_log:
                data = self.torch_log_fn(data + self.small)

        elif isinstance(data, np.ndarray):
            if self.add_sqrt:
                data = np.sqrt(data + self.small)
            if self.add_log:
                data = self.np_log_fn(data + self.small)

        else:
            raise TypeError("Input must be torch.Tensor or np.ndarray")

        output = self.subtransformer._transform(data=data)

        return output

    def detransform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.total_min is None or self.subtransformer is None:
            raise ValueError("Transformer not fitted")

        output = self.subtransformer.detransform(data=data)

        if isinstance(data, torch.Tensor):
            if self.add_log:
                output = self.torch_pow_fn(output) - self.small
            if self.add_sqrt:
                output = output**2 - self.small
            output = output + self.total_min

        elif isinstance(data, np.ndarray):
            if self.add_log:
                output = self.np_pow_fn(output) - self.small
            if self.add_sqrt:
                output = output**2 - self.small
            output = output + self.total_min

        else:
            raise TypeError("Input must be torch.Tensor or np.ndarray")

        return output

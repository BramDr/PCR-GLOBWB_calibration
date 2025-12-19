from __future__ import annotations
from functools import partial
from typing import Union
import warnings

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer
from nn.functional.StandardTransformer import StandardTransformer


def empty_fn(x):
    return x


def exponent_fn(x, exponent):
    return x**exponent


def np_log_fn(x):
    return np.log(x + 1)


def np_log2_fn(x):
    return np.log2(x + 1)


def np_log10_fn(x):
    return np.log10(x + 1)


def np_log_base_fn(x, base):
    return np.log(x + 1) / np.log(base)


def np_ilog_fn(x):
    return np.exp(x) - 1


def np_ilog2_fn(x):
    return 2**x - 1


def np_ilog10_fn(x):
    return 10**x - 1


def np_ilog_base_fn(x, base):
    return base**x - 1


def torch_log_fn(x):
    return torch.log(x + 1)


def torch_log2_fn(x):
    return torch.log2(x + 1)


def torch_log10_fn(x):
    return torch.log10(x + 1)


def torch_log_base_fn(x, base):
    return torch.log(x + 1) / np.log(base)


def torch_ilog_fn(x):
    return torch.exp(x) - 1


def torch_ilog2_fn(x):
    return 2**x - 1


def torch_ilog10_fn(x):
    return 10**x - 1


def torch_ilog_base_fn(x, base):
    return base**x - 1


class SuperStandardTransformer(ITransformer):
    def __init__(
        self,
        exponent: float = 1.0,
        log: bool = False,
        base: float | None = None,
        minimum: float | bool = False,
        maximum: float | bool = False,
    ):
        super(SuperStandardTransformer, self).__init__()

        if exponent != 1.0 and log:
            raise ValueError("Cannot use exponent and log at the same time")

        assert isinstance(minimum, (float, bool))
        assert isinstance(maximum, (float, bool))
        self.minimum = minimum
        self.maximum = maximum

        self.type = "standard"
        np_fn = empty_fn
        torch_fn = empty_fn
        np_ifn = empty_fn
        torch_ifn = empty_fn

        if exponent != 1.0:
            self.type = "exp_standard"
            np_fn = partial(exponent_fn, exponent=exponent)
            torch_fn = partial(exponent_fn, exponent=exponent)
            np_ifn = partial(exponent_fn, exponent=1.0 / exponent)
            torch_ifn = partial(exponent_fn, exponent=1.0 / exponent)

        if log:
            self.type = "log_standard"
            if base is None:
                np_fn = np_log_fn
                torch_fn = torch_log_fn
                np_ifn = np_ilog_fn
                torch_ifn = torch_ilog_fn
            elif base == 2:
                np_fn = np_log2_fn
                torch_fn = torch_log2_fn
                np_ifn = np_ilog2_fn
                torch_ifn = torch_ilog2_fn
            elif base == 10:
                np_fn = np_log10_fn
                torch_fn = torch_log10_fn
                np_ifn = np_ilog10_fn
                torch_ifn = torch_ilog10_fn
            else:
                np_fn = partial(np_log_base_fn, base=base)
                torch_fn = partial(torch_log_base_fn, base=base)
                np_ifn = partial(np_ilog_base_fn, base=base)
                torch_ifn = partial(torch_ilog_base_fn, base=base)

        self.np_fn = np_fn
        self.torch_fn = torch_fn
        self.np_ifn = np_ifn
        self.torch_ifn = torch_ifn

        self.subtransformer = None
        self.factor = None

        if self.type != "standard":
            if self.minimum is False:
                # minimum is required for log and exp transforms
                self.minimum = True

    def _transform_range(self, data):

        if self.minimum is not None or self.maximum is not None:
            if isinstance(data, torch.Tensor):
                data = torch.clip(data, min=self.minimum, max=self.maximum)
            elif isinstance(data, np.ndarray):
                data = np.clip(data, min=self.minimum, max=self.maximum)
            else:
                raise TypeError("Input must be torch.Tensor or np.ndarray")

        if self.type != "standard":
            assert self.minimum is not None
            data = data - self.minimum
            assert (data >= 0).all()

        data = data * self.factor

        return data

    def _detransform_range(self, data):
        data = data / self.factor

        if self.type != "standard":
            assert self.minimum is not None
            data = data + self.minimum

        if self.minimum is not None or self.maximum is not None:
            if isinstance(data, torch.Tensor):
                data = torch.clip(data, min=self.minimum, max=self.maximum)
            elif isinstance(data, np.ndarray):
                data = np.clip(data, min=self.minimum, max=self.maximum)
            else:
                raise TypeError("Input must be torch.Tensor or np.ndarray")

        return data

    def fit(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> SuperStandardTransformer:

        # Catch overflow errors (due to large data values)
        # These large values can explode in the exponential functions
        # decrease the factor until no overflow
        with warnings.catch_warnings():
            warnings.simplefilter("error")

            orig_data = data

            if self.minimum is True:
                self.minimum = data.min().item()
            elif self.minimum is False:
                self.minimum = None

            if self.maximum is True:
                self.maximum = data.max().item()
            elif self.maximum is False:
                self.maximum = None

            assert isinstance(self.minimum, (float, int, type(None)))
            assert isinstance(self.maximum, (float, int, type(None)))

            for factor_exponent in range(0, 10):
                self.factor = 10**-factor_exponent

                data = self._transform_range(orig_data)

                if isinstance(data, torch.Tensor):
                    data = self.torch_fn(data)
                elif isinstance(data, np.ndarray):
                    data = self.np_fn(data)
                else:
                    raise TypeError("Input must be torch.Tensor or np.ndarray")

                self.subtransformer = StandardTransformer()
                try:
                    self.subtransformer = self.subtransformer.fit(data=data)
                    break
                except RuntimeWarning as e:
                    if factor_exponent == 9:
                        raise e
                    print(
                        f"{e}, increasing factor to {10**-(factor_exponent + 1)}"
                    )

        self.state = {
            "subtransformer": self.subtransformer,
            "type": self.type,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "factor": self.factor,
        }

        return self

    def _transform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.subtransformer is None or self.factor is None:
            raise ValueError("Transformer not fitted")

        data = self._transform_range(data)

        if isinstance(data, torch.Tensor):
            data = self.torch_fn(data)
        elif isinstance(data, np.ndarray):
            data = self.np_fn(data)
        else:
            raise TypeError("Input must be torch.Tensor or np.ndarray")

        output = self.subtransformer._transform(data=data)

        return output

    def detransform(
        self, data: Union[np.ndarray, torch.Tensor]
    ) -> Union[np.ndarray, torch.Tensor]:
        if self.subtransformer is None or self.factor is None:
            raise ValueError("Transformer not fitted")

        output = self.subtransformer.detransform(data=data)

        if isinstance(output, torch.Tensor):
            output = self.torch_ifn(output)
        elif isinstance(output, np.ndarray):
            output = self.np_ifn(output)
        else:
            raise TypeError("Input must be torch.Tensor or np.ndarray")

        output = self._detransform_range(output)

        return output

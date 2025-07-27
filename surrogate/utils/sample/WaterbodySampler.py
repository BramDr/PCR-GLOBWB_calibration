from typing import Iterable

import torch

from utils.sample.ISampler import ISampler
from utils.types.WATERBODY_TYPES import WATERBODY_TYPES


class WaterbodySampler(ISampler):

    def __init__(
        self,
    ):
        super().__init__()

        self.sampler = None
        self.waterbody_type_iter = None

        self.current_waterbody_type = None

    def initialize(
        self,
        tensor: torch.Tensor,
        waterbody_types: torch.Tensor,
        **kwargs: torch.Tensor,
    ):
        assert self.sampler is None, "Already initialized"
        super().initialize(
            tensor=tensor, waterbody_types=waterbody_types, **kwargs
        )

        self.current_waterbody_type = None

        if tensor.shape[-2] != waterbody_types.size(0):
            raise ValueError(
                f"The penultimate dimension of samples {waterbody_types.shape} must match that of the tensor {tensor.shape}."
            )

        self.sampler = {}
        for waterbody_type in WATERBODY_TYPES:
            selection = waterbody_types == waterbody_type.value
            if not selection.any():
                continue
            indices = torch.nonzero(selection)[..., 0]
            self.sampler[waterbody_type] = indices

    def __iter__(self) -> Iterable:
        assert self.sampler is not None, "Uninitialized"

        self.current_waterbody_type = None

        self.waterbody_type_iter = iter(self.sampler.keys())
        self.iter = iter(self.sampler.values())

        return super().__iter__()

    def __next__(self) -> torch.Tensor:
        assert self.sampler is not None, "Uninitialized"

        try:
            indices = super().__next__()
            self.current_waterbody_type = next(self.waterbody_type_iter)
            return indices
        except StopIteration:
            self.sampler = None
            self.waterbody_type_iter = None
            raise StopIteration()

    def __len__(self) -> int:
        assert self.sampler is not None, "Uninitialized"
        return len(self.sampler)

    def __copy__(self):
        return WaterbodySampler()

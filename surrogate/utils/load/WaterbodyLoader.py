import copy
from typing import Sequence

import torch

from utils.load.ILoader import ILoader
from utils.sample.WaterbodySampler import WaterbodySampler


class WaterbodyLoader(ILoader):

    def __init__(
        self,
        sampler: WaterbodySampler,
        clone: bool = False,
    ):
        assert isinstance(sampler, WaterbodySampler)
        super().__init__(sampler=sampler, clone=clone)

    def _next_items(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            k: (t if t is None else t[..., indices, :])
            for k, t in self.tensors.items()
        }

    def reconstruct(
        self, **kwargs: Sequence[torch.Tensor]
    ) -> dict[str, torch.Tensor]:

        tensors = {k: torch.cat(t, dim=-2) for k, t in kwargs.items()}

        tracked_indices = self.sampler.tracked_indices
        tracked_indices = torch.cat(tracked_indices)
        indices = torch.argsort(tracked_indices)
        tensors = {k: t[..., indices, :] for k, t in tensors.items()}

        return tensors

    def __copy__(self):
        return WaterbodyLoader(
            sampler=copy.copy(self.sampler),
            clone=self.clone,
        )

    @property
    def current_waterbody_type(self):
        return self.sampler.current_waterbody_type

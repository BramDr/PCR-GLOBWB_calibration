import copy
from typing import Sequence

import torch
import torch.utils.data.sampler as sampler

from utils.load.ILoader import ILoader
from utils.sample.BatchSampler import BatchSampler


class BatchLoader(ILoader):

    def __init__(
        self,
        sampler: BatchSampler,
        clone: bool = False,
    ):
        assert isinstance(sampler, BatchSampler)
        super().__init__(sampler=sampler, clone=clone)

    def _next_items(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:

        expanded = {}
        for tensor in self.tensors.values():
            if tensor is None:
                continue

            if tensor.ndim == 3:
                expand = indices[None, :, None]
                expand = expand.expand(tensor.size(0), -1, tensor.size(-1))
            elif tensor.ndim == 2:
                expand = indices[:, None]
                expand = expand.expand(-1, tensor.size(-1))
            else:
                raise ValueError(
                    f"Unsupported tensor dimension: {tensor.ndim}"
                )

            expand = expand.to(tensor.device, non_blocking=True)
            expanded[tensor.device, tensor.shape] = expand

        return {
            k: (
                torch.gather(t, -2, expanded[(t.device, t.shape)])
                if t is not None
                else t
            )
            for k, t in self.tensors.items()
        }

    def reconstruct(
        self, **kwargs: Sequence[torch.Tensor]
    ) -> dict[str, torch.Tensor]:

        tensors = {k: torch.cat(t, dim=-2) for k, t in kwargs.items()}

        if self.sampler.shuffle:
            tracked_indices = self.sampler.tracked_indices
            tracked_indices = torch.cat(tracked_indices)
            indices = torch.argsort(tracked_indices)
            tensors = {k: t[..., indices, :] for k, t in tensors.items()}

        return tensors

    def __copy__(self):
        return BatchLoader(
            sampler=copy.copy(self.sampler),
            clone=self.clone,
        )

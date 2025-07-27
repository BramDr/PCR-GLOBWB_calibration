import copy
from typing import Sequence

import torch

from utils.load.ILoader import ILoader
from utils.sample.SequenceSampler import SequenceSampler


class SequenceLoader(ILoader):

    def __init__(
        self,
        sampler: SequenceSampler,
        clone: bool = False,
    ):
        assert isinstance(sampler, SequenceSampler)
        super().__init__(sampler=sampler, clone=clone)

    def initialize(
        self,
        tensors: dict[str, torch.Tensor],
        **kwargs: torch.Tensor,
    ) -> None:
        assert self.iter is None, "Already initialized"

        self.tensors = tensors

        template_tensor = None
        for tensor in self.tensors.values():
            if tensors is None:
                continue
            elif tensor.ndim == 2:
                continue
            template_tensor = tensor
            break
        assert template_tensor is not None, "No tensors provided"

        self.device = template_tensor.device
        self._initialize_sampler(
            tensor=template_tensor,
            **kwargs,
        )

    def _next_items(self, indices: torch.Tensor) -> dict[str, torch.Tensor]:

        expanded = {}
        for tensor in self.tensors.values():
            if tensor is None:
                continue
            elif tensor.ndim == 2:
                continue

            if tensor.ndim == 3:
                expand = indices[:, None, None]
                expand = expand.expand(-1, tensor.size(-2), tensor.size(-1))
            else:
                raise ValueError(
                    f"Unsupported tensor dimension: {tensor.ndim}"
                )

            expand = expand.to(tensor.device, non_blocking=True)
            expanded[tensor.device, tensor.shape] = expand

        return {
            k: (
                torch.gather(t, 0, expanded[(t.device, t.shape)])
                if t is not None and t.ndim != 2
                else t
            )
            for k, t in self.tensors.items()
        }

    def reconstruct(
        self, **kwargs: Sequence[torch.Tensor]
    ) -> dict[str, torch.Tensor]:

        tensors = {
            k: (torch.cat(t, dim=-3) if t[-1].ndim == 3 else t[-1])
            for k, t in kwargs.items()
        }

        return tensors

    def __copy__(self):
        return SequenceLoader(
            sampler=copy.copy(self.sampler),
            clone=self.clone,
        )

from typing import Iterable

import torch

from utils.sample.ISampler import ISampler


class OrderSampler(ISampler):

    def __init__(
        self,
    ):
        super().__init__()

        self.sampler = None
        self.order_iter = None

        self.current_order = None

    def initialize(
        self,
        tensor: torch.Tensor,
        orders: torch.Tensor,
        **kwargs,
    ):
        assert self.sampler is None, "Already initialized"
        super().initialize(tensor=tensor, orders=orders, **kwargs)

        self.current_order = None

        if tensor.shape[-2] != orders.size(0):
            raise ValueError(
                f"The penultimate dimension of samples {orders.shape} must match that of the tensor {tensor.shape}."
            )

        self.sampler = {}
        for order in torch.unique(orders):
            order = order.item()
            selection = orders == order
            if not selection.any():
                continue
            indices = torch.nonzero(selection)[..., 0]
            self.sampler[order] = indices

    def __iter__(self) -> Iterable:
        assert self.sampler is not None, "Uninitialized"

        self.current_order = None

        self.order_iter = iter(self.sampler.keys())
        self.iter = iter(self.sampler.values())

        return super().__iter__()

    def __next__(self) -> torch.Tensor:
        assert self.sampler is not None, "Uninitialized"

        try:
            indices = super().__next__()
            self.current_order = next(self.order_iter)
            return indices
        except StopIteration:
            self.sampler = None
            self.order_iter = None
            raise StopIteration()

    def __len__(self) -> int:
        assert self.sampler is not None, "Uninitialized"
        return len(self.sampler)

    def __copy__(self):
        return OrderSampler()

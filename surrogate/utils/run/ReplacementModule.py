from __future__ import annotations
from typing import Callable, Protocol

import torch


class Hook(Protocol):
    def __call__(
        transform_fn: Callable,
        detransform_fn: Callable,
        **kwargs: torch.Tensor | None,
    ) -> dict[str, torch.Tensor | None]: ...


class ReplacementModule:

    def __init__(
        self, transform_fn: Callable, detransform_fn: Callable
    ) -> None:
        self.tranform_fn = transform_fn
        self.detransform_fn = detransform_fn
        self.executer = None

    def register_executer(self, executer: Hook) -> None:
        self.executer = executer

    def deregister_executer(self, executer: Hook) -> None:
        if self.executer is not executer:
            raise ValueError("The provided executer is not registered.")
        self.executer = None

    def __call__(
        self,
        transform_kwargs: dict = {},
        detransform_kwargs: dict = {},
        **kwargs: torch.Tensor | None,
    ) -> dict[str, torch.Tensor | None]:

        if self.executer is not None:
            kwargs = self.executer(
                transform_fn=self.tranform_fn,
                detransform_fn=self.detransform_fn,
                transform_kwargs=transform_kwargs,
                detransform_kwargs=detransform_kwargs,
                **kwargs,
            )

        return kwargs

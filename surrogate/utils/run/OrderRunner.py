import torch
import numpy as np
import pandas as pd

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.OrderLoader import OrderLoader


class OrderRunner(ISuperRunner):

    def __init__(
        self,
        runner: IRunner,
        loader: OrderLoader,
        transfer: bool,
        transfer_features: tuple[str, str],
        ldd: pd.DataFrame,
    ) -> None:
        super().__init__(runner=runner, loader=loader)

        self.transfer = transfer
        self.transfer_features = transfer_features
        self.ldd = ldd

        self.runner.register_run_hook(self.on_runner_run)
        self.runner.register_run_features(features=[self.transfer_feature])

        self.transfer_from = None
        self.samples_from = None

    def initialize(self) -> None:
        super().initialize()

        self.reg_indices = None
        self.reg_downstream = None
        self.transfer = None

    def register_transfer(
        self,
        current_downstream: torch.Tensor,
    ) -> None:
        assert self.reg_indices is None
        assert self.reg_downstream is None
        assert self.transfer is None

        self.reg_downstream, self.reg_indices = torch.unique(
            current_downstream,
            return_inverse=True,
        )

    def on_runner_run(
        self,
        **kwargs: torch.Tensor,
    ) -> None:
        if not self.transfer:
            return

        self.store_transfer(**kwargs)

    def store_transfer(
        self,
        **kwargs: torch.Tensor,
    ) -> None:
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfer is None

        # Detransform
        tensor = kwargs[self.transfer_feature[0]]
        tensor = self.detransform(
            feature=self.transfer_feature[0],
            dataset="output",
            tensor=tensor,
        )

        # Map to downstream
        tshape = list(tensor.shape)
        tshape[-2] = self.reg_indices.size(0)
        ttensor = torch.empty(
            tuple(tshape),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        ttensor[..., self.reg_indices, :] = tensor

        # Store
        self.transfer = ttensor

    def execute_transfer(
        self, current_samples: torch.Tensor, **xs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfer is not None

        transfer_to = xs[self.transfer_feature[1]]
        transfer_to = torch.zeros_like(
            transfer_to,
            dtype=transfer_to.dtype,
            device=transfer_to.device,
        )

        # Map to samples
        indices = torch.searchsorted(self.reg_downstream, current_samples)
        tensor = self.transfer[..., indices, :]

        # Transform
        tensor = self.transform(
            feature=self.transfer_feature[1],
            dataset="input",
            tensor=tensor,
        )
        xs[self.transfer_feature[1]] = tensor

        # Cleanup
        self.reg_downstream = None
        self.reg_indices = None
        self.transfer = None

        return xs

    def run(
        self,
        verbose: int = 0,
        loader_kwargs: dict[str, torch.Tensor] = {},
        **kwargs: torch.Tensor | None,
    ) -> None:

        # Setup
        self.loader.initialize(tensors=kwargs, **loader_kwargs)
        self.initialize()

        # Run
        for index, xs in enumerate(self.loader):
            order = self.loader.current_order
            current_kwargs = self.loader.current_kwargs
            if verbose > 0:
                print(
                    f"running order {index} ({order}) out of {len(self.loader)}"
                )

            if (index > 0) and self.transfer:
                xs = self.execute_transfer(
                    current_samples=current_kwargs.pop("samples"),
                    **xs,
                )

            if (index < len(self.loader) - 1) and self.transfer:
                self.register_transfer(
                    current_downstream=current_kwargs.pop("downstream"),
                )

            self.runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

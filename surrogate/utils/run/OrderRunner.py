import torch

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.OrderLoader import OrderLoader


tensor = torch.zeros((3, 2, 1), dtype=torch.float32)
indices = torch.Tensor([0, 1, 1, 1]).to(dtype=torch.int64)
transfers = torch.arange(4, dtype=torch.float32)
transfers = transfers[None, :, None]
transfers = transfers.expand((tensor.shape[0], -1, -1))

indices_expanded = indices[None, ..., None]
indices_expanded = indices_expanded.expand(
    (tensor.shape[0], -1, tensor.shape[-1])
)
torch.scatter_add(tensor, -2, indices_expanded, transfers)


class OrderRunner(ISuperRunner):

    def __init__(
        self,
        runner: IRunner,
        loader: OrderLoader,
        transfer: bool,
        transfer_features: tuple[str, tuple[str, str]],
    ) -> None:
        super().__init__(runner=runner, loader=loader)

        # print(self.__class__.__name__, "__init__", transfer, transfer_features)

        self.transfer = transfer
        self.transfer_features = transfer_features

        ffeature = self.transfer_features[0]
        self.runner.register_run_features(features=[ffeature])

        key = self.transfer_features[1][0]
        tfeature = self.transfer_features[1][1]
        tindex = self.x_index(tfeature)
        self.transfer_indices = (ffeature, (key, tindex))

        self.transfers = None

    def initialize(self) -> None:
        super().initialize()

        self.reg_indices = None
        self.reg_downstream = None
        self.transfers = None

    def register_transfer(
        self,
        current_downstream: torch.Tensor,
    ) -> None:
        assert self.reg_indices is None
        assert self.reg_downstream is None
        assert self.transfers is None

        # print(self.__class__.__name__, "register_transfer", current_downstream)

        self.reg_downstream, self.reg_indices = torch.unique(
            current_downstream,
            return_inverse=True,
        )

    def on_runner_run(
        self,
        **kwargs: torch.Tensor,
    ) -> None:
        super().on_runner_run(**kwargs)
        if not self.transfer:
            return
        if self.loader.current_order == self.loader_count - 1:
            return
        self.store_transfer(**kwargs)

    def store_transfer(
        self,
        **kwargs: torch.Tensor,
    ) -> None:
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfers is None

        # print(self.__class__.__name__, "store_transfer", kwargs.keys())

        ffeature = self.transfer_features[0]

        # Detransform
        ftensor = kwargs[ffeature]
        ftensor = self.detransform(
            feature=ffeature,
            dataset="output",
            tensor=ftensor,
        )

        # Create
        tshape = list(ftensor.shape)
        tshape[-2] = self.reg_indices.size(0)
        ttensor = torch.zeros(
            tuple(tshape),
            dtype=ftensor.dtype,
            device=ftensor.device,
        )

        # Map
        indices = self.reg_indices[None, ..., None]
        indices = indices.expand(tshape)
        indices = indices.to(device=ftensor.device)
        ttensor = torch.scatter_add(
            ttensor,
            -2,
            indices,
            ftensor,
        )

        # Store
        self.transfers = ttensor

    def execute_transfer(
        self, current_samples: torch.Tensor, **xs: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfers is not None

        # print(
        #     self.__class__.__name__,
        #     "execute_transfer",
        #     current_samples,
        #     xs.keys(),
        # )

        key = self.transfer_indices[1][0]
        tfeature = self.transfer_features[1][1]
        tindex = self.transfer_indices[1][1]

        ttensor = xs[key][..., [tindex]]
        ftensor = self.transfers.to(device=ttensor.device)

        # Create
        ttensor = torch.zeros_like(
            ttensor,
            dtype=ttensor.dtype,
            device=ttensor.device,
        )

        # Map
        indices = torch.searchsorted(self.reg_downstream, current_samples)
        selection = torch.isin(current_samples, self.reg_downstream)
        ttensor[..., selection, :] = ftensor[..., indices[selection], :]
        ttensor = ttensor.to(device=ttensor.device)

        # Transform
        ttensor = self.transform(
            feature=tfeature,
            dataset="input",
            tensor=ttensor,
        )
        xs[key][..., [tindex]] = ttensor

        # Cleanup
        self.reg_indices = None
        self.reg_downstream = None
        self.transfers = None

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

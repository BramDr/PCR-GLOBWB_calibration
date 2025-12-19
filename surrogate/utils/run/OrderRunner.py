import torch

from utils.run.ISuperRunner import ISuperRunner
from utils.run.IRunner import IRunner
from utils.load.OrderLoader import OrderLoader


class OrderRunner(ISuperRunner):

    def _swap_flux_mean_features(
        self, features: tuple[str, tuple[str, tuple[str, str]]]
    ) -> tuple[str, tuple[str, tuple[str, str]]]:

        ffeature, (key, (tfeature_flux, tfeature_mean)) = (
            self.transfer_features
        )

        if tfeature_flux.endswith("_flux") and tfeature_mean.endswith("_mean"):
            pass
        elif tfeature_flux.endswith("_mean") and tfeature_mean.endswith(
            "_flux"
        ):
            tfeature_flux, tfeature_mean = (
                tfeature_mean,
                tfeature_flux,
            )
        else:
            raise ValueError(
                f"Features {tfeature_flux} and {tfeature_mean} do not end with '_flux' and '_mean' respectively."
            )

        features = (
            ffeature,
            (
                key,
                (
                    tfeature_flux,
                    tfeature_mean,
                ),
            ),
        )

        return features

    def __init__(
        self,
        runner: IRunner,
        loader: OrderLoader,
        transfer: bool,
        transfer_features: tuple[str, tuple[str, str]],
        area_key: str,
        area_feature: str,
    ):
        super().__init__(runner=runner, loader=loader)

        self.transfer = transfer
        self.transfer_features = transfer_features

        self.transfer_indices = ()

        if self.transfer:
            # Swap to features so they order flux and then mean
            self.transfer_features = self._swap_flux_mean_features(
                features=self.transfer_features
            )

            # Register run
            ffeature = self.transfer_features[0]
            self.runner.register_run_features(features=[ffeature])

            # Store integrate indices
            key = self.transfer_features[1][0]
            tfeature_flux, tfeature_mean = self.transfer_features[1][1]
            tindex_flux = self.x_index(tfeature_flux)
            tindex_mean = self.x_index(tfeature_mean)
            self.transfer_indices = (
                ffeature,
                (key, (tindex_flux, tindex_mean)),
            )

        self.area_key = area_key
        self.area_feature = area_feature
        index = runner.x_index(feature=self.area_feature)
        self.area_index = index

        self.reg_indices = None
        self.reg_downstream = None
        self.transfers = None
        self.loader_kwargs = None

    def initialize(self):
        super().initialize()
        self.reg_indices = None
        self.reg_downstream = None
        self.transfers = None
        self.loader_kwargs = {}

    def register_transfer(
        self,
        current_downstream: torch.Tensor,
        loader_kwargs: dict[str, torch.Tensor],
    ):
        assert self.reg_indices is None
        assert self.reg_downstream is None
        assert self.transfers is None

        # print(self.__class__.__name__, "register_transfer", current_downstream)

        self.reg_downstream, self.reg_indices = torch.unique(
            current_downstream,
            return_inverse=True,
        )
        self.loader_kwargs = loader_kwargs

    def on_runner_run(
        self,
        **kwargs: torch.Tensor,
    ):
        reached_pit = self.loader.current_order == self.loader_count - 1
        super().on_runner_run(**kwargs)
        if not self.transfer:
            return
        if reached_pit:
            return
        self.store_transfer(**kwargs)

    def store_transfer(
        self,
        **kwargs: torch.Tensor,
    ):
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfers is None

        # print(self.__class__.__name__, "store_transfer", kwargs.keys())

        ffeature = self.transfer_features[0]
        ftensor = kwargs[ffeature]

        # Transfer indices
        indices = self.reg_indices[None, ..., None]
        if "cuda" in str(ftensor.device):
            indices = indices.to(device=ftensor.device, non_blocking=True)

        # Detransform
        ftensor = self.detransform(
            feature=ffeature,
            dataset="output",
            tensor=ftensor,
            **self.loader_kwargs,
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
        indices = indices.expand(tshape)
        ttensor = torch.scatter_add(
            ttensor,
            -2,
            indices,
            ftensor,
        )

        # Store
        self.transfers = ttensor

    def execute_transfer(
        self,
        loader_kwargs: dict[str, torch.Tensor],
        **xs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        assert self.reg_indices is not None
        assert self.reg_downstream is not None
        assert self.transfers is not None

        x_area = xs[self.area_key]
        area = x_area[..., [self.area_index]]
        samples = loader_kwargs["samples"]

        # print(
        #     self.__class__.__name__,
        #     "execute_transfer",
        #     current_samples,
        #     xs.keys(),
        # )

        key = self.transfer_indices[1][0]
        tfeature_flux, tfeature_mean = self.transfer_features[1][1]
        tindex_flux, tindex_mean = self.transfer_indices[1][1]

        # Create
        ttensor = xs[key][..., [tindex_flux]]
        ttensor = torch.zeros_like(
            ttensor,
            dtype=ttensor.dtype,
            device=ttensor.device,
        )

        # Map
        ftensor = self.transfers.to(device=ttensor.device)
        indices = torch.searchsorted(self.reg_downstream, samples)
        selection = torch.isin(samples, self.reg_downstream)
        ttensor[..., selection, :] = ftensor[..., indices[selection], :]
        ttensor = ttensor.to(device=ttensor.device)

        # Flux to mean
        ttensor_flux = ttensor
        ttensor_mean = ttensor / (86400 * area)

        # Transform
        ttensor_flux = self.transform(
            feature=tfeature_flux,
            dataset="input",
            tensor=ttensor_flux,
            **loader_kwargs,
        )
        ttensor_mean = self.transform(
            feature=tfeature_mean,
            dataset="input",
            tensor=ttensor_mean,
            **loader_kwargs,
        )
        xs[key][..., tindex_flux] = ttensor_flux[..., 0]
        xs[key][..., tindex_mean] = ttensor_mean[..., 0]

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
    ):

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
                    loader_kwargs=current_kwargs,
                    **xs,
                )

            if (index < len(self.loader) - 1) and self.transfer:
                self.register_transfer(
                    current_downstream=current_kwargs.pop("downstream"),
                    loader_kwargs=current_kwargs,
                )

            self.runner.run(
                **xs,
                loader_kwargs=current_kwargs,
                verbose=verbose - 1,
            )

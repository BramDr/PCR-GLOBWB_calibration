import torch
import numpy as np

from utils.predict.ISuperPredicter import ISuperPredicter
from utils.predict.IPredicter import IPredicter
from utils.run.IRunner import IRunner
from utils.run.WaterbodyRunner import WaterbodyRunner
from utils.types.WATERBODY_TYPES import WATERBODY_TYPES


class WaterbodyPredicter(ISuperPredicter):

    def __init__(
        self,
        predicters: dict[WATERBODY_TYPES, IPredicter],
        runner: WaterbodyRunner,
    ) -> None:

        self.predicters = predicters

        predicter = predicters[list(WATERBODY_TYPES)[0]]
        super().__init__(predicter=predicter, runner=runner)

        for predicter in self.predicters.values():
            if predicter == self.predicter:
                continue
            predicter.register_predict_hook(hook=self.on_predicter_predict)

        self.derive = runner.derive
        self.discharge_feature = runner.discharge_feature
        self.discharge_index = np.nonzero(
            self.runner.y_features() == self.discharge_feature
        )[0][0]

        self.discharge = None

    def initialize(self) -> None:
        super().initialize()
        self.discharge = None

    def register_predict_features(self, features: list[str]) -> None:
        if "y" in features:
            self.runner.register_derive_hook(self.on_runner_derive)

        super().register_predict_features(features=features)
        for predicter in self.predicters.values():
            if predicter == self.predicter:
                continue
            predicter.register_predict_features(features=features)

    def on_runner_derive(self, discharge: torch.Tensor) -> None:
        self.discharge = discharge

    def on_predicter_predict(self, **kwargs: torch.Tensor | None) -> None:

        if self.derive:
            assert (
                self.discharge is not None
            ), "Discharge must be set before prediction."
            y = kwargs["y"]
            discharge = self.discharge.to(y.device)
            y[..., [self.discharge_index]] = discharge
            kwargs["y"] = y
            self.discharge = None

        super().on_predicter_predict(**kwargs)

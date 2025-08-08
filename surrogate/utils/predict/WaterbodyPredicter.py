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

    def register_predict_features(self, features: list[str]) -> None:
        super().register_predict_features(features=features)
        for predicter in self.predicters.values():
            if predicter == self.predicter:
                continue
            predicter.register_predict_features(features=features)

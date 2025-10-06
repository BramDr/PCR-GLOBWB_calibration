from utils.types.SURROGATE_TYPES import SURROGATE_TYPES
from utils.predict.IPredicter import IPredicter
from utils.run.SurrogateRunner import SurrogateRunner
from utils.predict.ICombinedPredicter import ICombinedPredicter


class SurrogatePredicter(ICombinedPredicter):

    def __init__(
        self,
        predicters: dict[SURROGATE_TYPES, IPredicter],
        runner: SurrogateRunner,
    ) -> None:
        predicters = {k.value: v for k, v in predicters.items()}
        super().__init__(predicters=predicters, runner=runner)

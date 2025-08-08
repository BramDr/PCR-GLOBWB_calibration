from utils.train.ICombinedTrainer import ICombinedTrainer
from utils.train.ITrainer import ITrainer
from utils.run.SurrogateRunner import SurrogateRunner
from utils.types.SURROGATE_TYPES import SURROGATE_TYPES


class SurrogateSuperTrainer(ICombinedTrainer):

    def __init__(
        self,
        runner: SurrogateRunner,
        trainers: dict[SURROGATE_TYPES, ITrainer],
    ) -> None:
        trainers = {k.value: v for k, v in trainers.items()}
        super().__init__(trainers=trainers, runner=runner)

from utils.train.ITrainer import ITrainer
from utils.run.TransferRunner import TransferRunner
from utils.types.TRANSFER_TYPES import TRANSFER_TYPES
from utils.train.ICombinedTrainer import ICombinedTrainer


class TransferSuperTrainer(ICombinedTrainer):

    def __init__(
        self,
        runner: TransferRunner,
        trainers: dict[TRANSFER_TYPES, ITrainer],
    ) -> None:
        trainers = {k.value: v for k, v in trainers.items()}
        super().__init__(runner=runner, trainers=trainers)

from utils.train.ISuperTrainer import ISuperTrainer
from utils.train.ITrainer import ITrainer
from utils.run.BatchRunner import BatchRunner


class BatchSuperTrainer(ISuperTrainer):

    def __init__(self, runner: BatchRunner, trainer: ITrainer):
        super().__init__(runner=runner, trainer=trainer)

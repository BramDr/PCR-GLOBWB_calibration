from utils.train.ISuperTrainer import ISuperTrainer
from utils.train.ITrainer import ITrainer
from utils.run.OrderRunner import OrderRunner


class OrderSuperTrainer(ISuperTrainer):

    def __init__(self, runner: OrderRunner, trainer: ITrainer):
        super().__init__(runner=runner, trainer=trainer)

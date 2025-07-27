from utils.predict.ISuperPredicter import ISuperPredicter
from utils.predict.IPredicter import IPredicter
from utils.run.OrderRunner import OrderRunner


class OrderPredicter(ISuperPredicter):

    def __init__(self, predicter: IPredicter, runner: OrderRunner) -> None:
        super().__init__(predicter=predicter, runner=runner)

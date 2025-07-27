from utils.predict.ISuperPredicter import ISuperPredicter
from utils.predict.IPredicter import IPredicter
from utils.run.BatchRunner import BatchRunner


class BatchPredicter(ISuperPredicter):

    def __init__(self, predicter: IPredicter, runner: BatchRunner) -> None:
        super().__init__(predicter=predicter, runner=runner)

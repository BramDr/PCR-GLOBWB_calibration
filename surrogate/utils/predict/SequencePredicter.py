from utils.predict.ISuperPredicter import ISuperPredicter
from utils.predict.IPredicter import IPredicter
from utils.run.SequenceRunner import SequenceRunner


class SequencePredicter(ISuperPredicter):

    def __init__(self, predicter: IPredicter, runner: SequenceRunner) -> None:
        super().__init__(predicter=predicter, runner=runner)

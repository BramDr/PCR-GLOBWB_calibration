from utils.types.TRANSFER_TYPES import TRANSFER_TYPES
from utils.predict.IPredicter import IPredicter
from utils.run.TransferRunner import TransferRunner
from utils.predict.ICombinedPredicter import ICombinedPredicter


class TransferPredicter(ICombinedPredicter):

    def __init__(
        self,
        predicters: dict[TRANSFER_TYPES, IPredicter],
        runner: TransferRunner,
    ) -> None:
        predicters = {k.value: v for k, v in predicters.items()}
        super().__init__(predicters=predicters, runner=runner)

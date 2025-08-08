import torch

from utils.run.SequenceRunner import SequenceRunner
from utils.train.ITrainer import ITrainer
from utils.train.ISuperTrainer import ISuperTrainer
from utils.train.ICombinedTrainer import ICombinedTrainer


class SequenceSuperTrainer(ISuperTrainer):

    def __init__(
        self,
        runner: SequenceRunner,
        trainer: ITrainer,
        spinup_steps: int,
    ) -> None:
        super().__init__(runner=runner, trainer=trainer)

        self.spinup_steps = spinup_steps

        self.root_trainers = self.get_root_trainers(trainer)

        self.step = None

    def get_root_trainers(self, trainer: ITrainer) -> ITrainer:
        if isinstance(trainer, ISuperTrainer):
            return self.get_root_trainers(trainer.trainer)
        if isinstance(trainer, ICombinedTrainer):
            trainers = [
                self.get_root_trainers(t) for t in trainer.trainers.values()
            ]
            trainers = [t for sublist in trainers for t in sublist]
            return trainers
        if isinstance(trainer, ITrainer):
            return [trainer]

        raise NotImplementedError()

    def on_trainer_train(self, loss: torch.Tensor) -> None:
        self.step += 1
        if self.step < self.spinup_steps:
            loss = None
        else:
            for root_trainer in self.root_trainers:
                root_trainer.set_optimize(True)
        super().on_trainer_train(loss)

    def on_train(self) -> None:
        self.losses = [l for l in self.losses if l is not None]
        self.step = None
        super().on_train()

    def initialize(
        self, loader_kwargs: dict[str, torch.Tensor] = {}, **kwargs
    ) -> None:
        self.step = 0
        for root_trainer in self.root_trainers:
            root_trainer.set_optimize(False)

        super().initialize(loader_kwargs=loader_kwargs, **kwargs)

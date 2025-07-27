import torch

from utils.run.SequenceRunner import SequenceRunner
from utils.train.ITrainer import ITrainer
from utils.train.ISuperTrainer import ISuperTrainer
from utils.train.TransferSuperTrainer import TransferSuperTrainer
from utils.train.SurrogateSuperTrainer import SurrogateSuperTrainer
from utils.train.SurrogateTrainer import SurrogateTrainer
from utils.train.ModuleTrainer import ModuleTrainer


class SequenceTrainer(ISuperTrainer):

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
        if isinstance(trainer, ModuleTrainer):
            return [trainer]
        if isinstance(trainer, SurrogateTrainer):
            return [trainer]

        if isinstance(trainer, ISuperTrainer):
            return self.get_root_trainers(trainer.trainer)

        trainers = None
        if isinstance(trainer, TransferSuperTrainer):
            trainers = [
                self.get_root_trainers(t) for t in trainer.trainers.values()
            ]
        elif isinstance(trainer, SurrogateSuperTrainer):
            trainers = [
                self.get_root_trainers(t) for t in trainer.trainers.values()
            ]

        if trainers is not None:
            trainers = [t for sublist in trainers for t in sublist]
            return trainers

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

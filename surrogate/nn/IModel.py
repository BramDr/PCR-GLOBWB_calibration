from __future__ import annotations
import pathlib as pl
import abc

import torch
import numpy as np

from nn.functional.Transformer import Transformer


class IModel(abc.ABC, torch.nn.Module):

    @abc.abstractproperty
    def input_features(self) -> np.ndarray:
        pass

    @abc.abstractproperty
    def output_features(self) -> np.ndarray:
        pass

    @abc.abstractproperty
    def input_transformers(self) -> dict[str, Transformer]:
        pass

    @abc.abstractproperty
    def output_transformers(self) -> dict[str, Transformer]:
        pass

    @abc.abstractmethod
    def save(self, out_dir: pl.Path):
        pass

    @staticmethod
    @abc.abstractmethod
    def load(save_dir: pl.Path, dropout_rate: float = 0, gpu: int = 0) -> IModel:
        pass

    @staticmethod
    @abc.abstractmethod
    def exists(save_dir: pl.Path) -> bool:
        pass

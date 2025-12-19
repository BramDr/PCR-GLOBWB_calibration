from __future__ import annotations
import pathlib as pl
import abc

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer


class IModel(abc.ABC, torch.nn.Module):

    @property
    @abc.abstractmethod
    def input_features(self) -> np.ndarray:
        pass

    @property
    @abc.abstractmethod
    def output_features(self) -> np.ndarray:
        pass

    @property
    @abc.abstractmethod
    def input_transformers(self) -> dict[str, ITransformer]:
        pass

    @property
    @abc.abstractmethod
    def output_transformers(self) -> dict[str, ITransformer]:
        pass

    @abc.abstractmethod
    def save(self, out_dir: pl.Path):
        pass

    @staticmethod
    @abc.abstractmethod
    def load(
        save_dir: pl.Path, dropout_rate: float = 0, gpu: int = 0
    ) -> IModel:
        pass

    @staticmethod
    @abc.abstractmethod
    def exists(save_dir: pl.Path) -> bool:
        pass

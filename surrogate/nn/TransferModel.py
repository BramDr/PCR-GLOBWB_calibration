from __future__ import annotations
from typing import Optional, Sequence
import pathlib as pl
import pickle

import torch
import numpy as np

from nn.functional.ITransformer import ITransformer


class TransferModel(torch.nn.Module):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_sizes: Sequence[int],
        dropout_rate: float = 0,
        input_features: Optional[np.ndarray] = None,
        output_features: Optional[np.ndarray] = None,
        input_transformers: Optional[dict[str, Optional[ITransformer]]] = None,
        output_transformers: Optional[
            dict[str, Optional[ITransformer]]
        ] = None,
        gpu: int = 0,
        seed: int | None = None,
    ):
        super().__init__()

        self.input_size = input_size
        self.output_size = output_size

        self._input_features = input_features
        if input_features is not None and len(input_features) != input_size:
            raise ValueError(
                "Input features length is not identical to the input size"
            )

        self._input_transformers = input_transformers
        if (
            input_transformers is not None
            and len(input_transformers) != input_size
        ):
            raise ValueError(
                "Input transformers length is not identical to the input size"
            )

        self._output_features = output_features
        if output_features is not None and len(output_features) != output_size:
            raise ValueError(
                "Output features length is not identical to the output size"
            )

        self._output_transformers = output_transformers
        if (
            output_transformers is not None
            and len(output_transformers) != output_size
        ):
            raise ValueError(
                "Output transformers length is not identical to the output size"
            )

        if seed is not None:
            torch.manual_seed(seed=seed)

        layers = []
        for index, hidden_size in enumerate(hidden_sizes):

            if index == len(hidden_sizes) - 1:
                hidden_size = output_size

            linear = torch.nn.Linear(
                in_features=input_size, out_features=hidden_size
            )
            layers.append(linear)

            if index != len(hidden_sizes) - 1:
                dropout = torch.nn.Dropout(p=dropout_rate)
                layers.append(dropout)

                layers.append(torch.nn.ReLU())

            input_size = hidden_size

        self.linear = torch.nn.Sequential(*layers)

        if gpu >= 0:
            self.to("cuda:{}".format(gpu))

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.linear(tensor)

    def __repr__(self):
        return f"{type(self).__name__} with\n{self.linear}"

    @property
    def input_features(self) -> np.ndarray:
        return self._input_features

    @property
    def output_features(self) -> np.ndarray:
        return self._output_features

    @property
    def input_transformers(self) -> dict[str, ITransformer]:
        return self._input_transformers

    @property
    def output_transformers(self) -> dict[str, ITransformer]:
        return self._output_transformers

    @property
    def device(self) -> str:
        return next(iter(self.parameters())).device

    def save(self, out_dir: pl.Path):

        state_dict = self.state_dict()
        state_dict_file = pl.Path("{}/state_dict.pt".format(out_dir))
        state_dict_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state_dict, state_dict_file)

        meta = {
            "input_features": self.input_features,
            "output_features": self.output_features,
            "input_transformers": self.input_transformers,
            "output_transformers": self.output_transformers,
        }
        meta_file = pl.Path("{}/model_meta.pkl".format(out_dir))
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_file, "wb") as f:
            pickle.dump(meta, f)

    @staticmethod
    def load(
        save_dir: pl.Path, dropout_rate: float = 0, gpu: int = 0
    ) -> TransferModel:

        meta_file = pl.Path("{}/model_meta.pkl".format(save_dir))
        with open(meta_file, "rb") as f:
            meta = pickle.load(f)

        input_features = meta["input_features"]
        output_features = meta["output_features"]
        input_transformers = meta["input_transformers"]
        output_transformers = meta["output_transformers"]

        state_dict_file = pl.Path("{}/state_dict.pt".format(save_dir))
        state_dict = torch.load(state_dict_file, map_location="cpu")

        keys = [
            key
            for key in state_dict.keys()
            if "linear" in key and "weight" in key
        ]
        input_size = [state_dict[key].shape[1] for key in keys][0]
        output_size = [state_dict[key].shape[0] for key in keys][-1]
        hidden_sizes = [state_dict[key].shape[0] for key in keys]

        model = TransferModel(
            input_size=input_size,
            output_size=output_size,
            hidden_sizes=hidden_sizes,
            input_features=input_features,
            output_features=output_features,
            input_transformers=input_transformers,
            output_transformers=output_transformers,
            dropout_rate=dropout_rate,
            gpu=gpu,
        )
        model.load_state_dict(state_dict=state_dict)
        return model

    @staticmethod
    def exists(save_dir: pl.Path) -> bool:

        meta_file = pl.Path("{}/model_meta.pkl".format(save_dir))
        state_dict_file = pl.Path("{}/state_dict.pt".format(save_dir))

        return meta_file.exists() and state_dict_file.exists()

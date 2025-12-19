from __future__ import annotations
from typing import Optional, Sequence
import pathlib as pl
import pickle

from nn.functional.ITransformer import ITransformer


class TData:
    def __init__(self, transformers: Optional[dict[str, ITransformer]] = None):
        self.transformers = transformers

    def _load_transformer_feature(
        self,
        feature: str,
        directory: pl.Path,
        verbose: int = 1,
    ) -> ITransformer:
        transformer_file = directory / f"{feature}_transformer.pkl"
        if not transformer_file.exists():
            raise FileNotFoundError(
                f"no transformer files found for feature: {feature}"
            )

        with open(transformer_file, "rb") as file:
            transformer = pickle.load(file)

        if verbose > 0:
            print(f"loaded file: transformer {str(transformer)}")

        return transformer

    def load(
        self,
        directory: pl.Path,
        features: Sequence[str],
        verbose: int = 0,
    ) -> TData:

        transformers = {}
        for feature in features:
            transformer = self._load_transformer_feature(
                feature=feature,
                directory=directory,
                verbose=verbose - 1,
            )
            transformers[str(feature)] = transformer

        self.transformers = transformers
        if verbose > 0:
            print(f"loaded {self}")

        return self

    def __repr__(self):
        string = f"{type(self).__name__}"
        if self.transformers is not None:
            string += (
                f" with transformers [{len(self.transformers.keys())} keys]"
            )
        else:
            string += f" without transformers [None]"
        return string

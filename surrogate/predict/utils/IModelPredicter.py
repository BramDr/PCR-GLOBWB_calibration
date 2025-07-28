import abc
from typing import Iterable

import torch

from nn.IModel import IModel
from utils.predict.IPredicter import IPredicter


class IModelPredicter(abc.ABC):

    def __init__(
        self,
        predicter: IPredicter,
        model: IModel,
    ) -> None:

        self.predicter = predicter

        self.model = model

        self.predicter.register_predict_hook(self.on_predicter_predict)

        self.ys = None

    def on_predicter_predict(self, **kwargs) -> None:
        self.ys = kwargs

    def initialize(self, **kwargs) -> None:
        self.ys = None

    def make_iterable(self, **kwargs) -> None:
        iterable_kwargs = {}
        for key, value in kwargs.items():
            if value is None:
                iterable_kwargs[key] = None
            elif isinstance(value, torch.Tensor):
                iterable_kwargs[key] = [value]
            else:
                if not isinstance(value, Iterable):
                    raise TypeError(
                        f"Expected {key} to be an Iterable or None, got {type(value)}"
                    )
                iterable_kwargs[key] = value
        return iterable_kwargs

    def run(
        self,
        loader_kwargs: dict[str, torch.Tensor] = {},
        verbose: int = 0,
        **kwargs: torch.Tensor | Iterable[torch.Tensor],
    ) -> None:

        self.initialize()
        kwargs = self.make_iterable(**kwargs)

        # Run
        template_key = next(iter(kwargs.keys()))
        template_len = len(kwargs[template_key])
        kwargs_iter = {k: iter(v) for k, v in kwargs.items()}

        with torch.no_grad():
            for index in range(template_len):
                if (verbose > 1) and (template_len > 1):
                    print(f"prediction data {index} out of {template_len}")

                xs = {k: next(v) for k, v in kwargs_iter.items()}

                for k, x in xs.items():
                    if torch.isnan(x).any():
                        raise ValueError(
                            f"NaNs detected in prediction data {k}"
                        )

                # Predict
                self.predicter.run(
                    **xs, loader_kwargs=loader_kwargs, verbose=verbose - 1
                )

        # Report
        if verbose > 0:
            reporting = "predicted:\n"
            max_key_length = max(len(k) for k in self.ys.keys())
            for k, v in self.ys.items():
                key_length = len(k)
                key_space = " " * (max_key_length - key_length)
                reporting += f"{k}{key_space}\t{v.shape}\n"
            print(reporting)

        # Return
        return self.ys

    def __repr__(self):
        string = f"{type(self).__name__}"
        string += f" with predicter"
        return string

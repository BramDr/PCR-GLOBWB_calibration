import abc
import time
from typing import Iterable, Iterator

import torch

from nn.IModel import IModel
from utils.predict.IPredicter import IPredicter


class IModelPredicter(abc.ABC):

    def __init__(
        self,
        predicter: IPredicter,
        model: IModel,
    ):

        self.predicter = predicter

        self.model = model

        self.predicter.register_predict_hook(self.on_predicter_predict)

        self.ys = None

    def on_predicter_predict(self, **kwargs):
        for k, v in kwargs.items():
            if k not in self.ys:
                self.ys[k] = []
            self.ys[k].append(v)

    def initialize(self, **kwargs):
        self.ys = {}

    def make_iterable(self, **kwargs):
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

    def _run_iterable(
        self,
        length: int,
        loader_kwargs: dict[str, Iterator[torch.Tensor]],
        predicter: IPredicter,
        verbose: int,
        **kwargs: Iterator[torch.Tensor],
    ):
        for index in range(length):
            if (verbose > 1) and (length > 1):
                print(f"Predicting data {index} out of {length}")

            ptime = time.perf_counter()

            xs = {k: next(v) for k, v in kwargs.items()}
            loaders = {k: next(v) for k, v in loader_kwargs.items()}

            for k, x in xs.items():
                if torch.isnan(x).any():
                    raise ValueError(f"NaNs detected in predicting data {k}")

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Data preparation took {ptime:.2f} seconds")

            ptime = time.perf_counter()

            # Predict
            predicter.run(
                **xs,
                loader_kwargs=loaders,
                verbose=verbose - 1,
            )

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Predicter run took {ptime:.2f} seconds")

    def _report(self):
        reporting = "predicted:\n"
        max_key_length = max(len(k) for k in self.ys.keys())
        for k, vs in self.ys.items():
            key_length = len(k)
            key_space = " " * (max_key_length - key_length)

            shape = list(vs[0].shape)
            if len(vs) > 1:
                for v in vs[1:]:
                    shape[1] += list(v.shape)[1]
            shape = torch.Size(shape)

            reporting += f"{k}{key_space}\t{shape}\n({len(vs)} chunks)\n"
        print(reporting)

    def run(
        self,
        loader_kwargs: (
            dict[str, torch.Tensor] | dict[str, Iterable[torch.Tensor]]
        ) = {},
        verbose: int = 0,
        **kwargs: torch.Tensor | Iterable[torch.Tensor],
    ):

        self.initialize()

        template_key = next(iter(kwargs.keys()))
        template_value = kwargs[template_key]
        started_iterable = not isinstance(template_value, torch.Tensor)

        kwargs = self.make_iterable(**kwargs)
        loader_kwargs = self.make_iterable(**loader_kwargs)

        # Run
        template_key = next(iter(kwargs.keys()))
        template_len = len(kwargs[template_key])
        kwargs = {k: iter(v) for k, v in kwargs.items()}
        loader_kwargs = {k: iter(v) for k, v in loader_kwargs.items()}

        with torch.no_grad():
            ptime = time.perf_counter()

            self._run_iterable(
                length=template_len,
                loader_kwargs=loader_kwargs,
                predicter=self.predicter,
                verbose=verbose,
                **kwargs,
            )

            ptime = time.perf_counter() - ptime
            if verbose > 1:
                print(f"Prediction took {ptime:.2f} seconds")

        # Report
        self._report()

        # Return
        if not started_iterable:
            self.ys = {k: v[0] for k, v in self.ys.items()}
        return self.ys

    def __repr__(self):
        string = f"{type(self).__name__}"
        string += f" with predicter"
        return string

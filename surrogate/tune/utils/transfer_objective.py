import pathlib as pl
import optuna as op
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from nn.TransferModel import TransferModel
from utils.data.TData import TData
from train.utils.BatchModelTrainer import BatchModelTrainer
from predict.utils.BatchModelPredicter import BatchModelPredicter
from nn.functional.StandardTransformer import StandardTransformer


def transfer_objective(
    trial: op.Trial,
    in_features: list[str],
    out_features: list[str],
    xs: dict[str, torch.Tensor],
    ytrues: dict[str, torch.Tensor],
    samples: dict[str, torch.Tensor],
    nepochs: int,
    n_linears: list[int],
    sample_sizes: list[int],
    hidden_sizes: list[int],
    dropout_rates: list[float],
    learning_rates: list[float],
    transformer_types: list[str],
    transform_input_dir: pl.Path,
    transform_output_dir: pl.Path,
    trial_fraction: float = 0.1,
    gpu: int = 0,
):
    print(trial.number)

    # Setup trial
    n_linear = trial.suggest_int(
        name="n_linear", low=min(n_linears), high=max(n_linears)
    )
    sample_size = trial.suggest_int(
        name="sample_size",
        low=sample_sizes[0],
        high=sample_sizes[-1],
        log=True,
    )
    hidden_size = trial.suggest_int(
        name="hidden_size", low=hidden_sizes[0], high=hidden_sizes[-1]
    )
    dropout_rate = trial.suggest_float(
        name="dropout_rate", low=dropout_rates[0], high=dropout_rates[-1]
    )
    learning_rate = trial.suggest_float(
        name="learning_rate",
        low=learning_rates[0],
        high=learning_rates[-1],
        log=True,
    )
    transformer_type = trial.suggest_categorical(
        name="transformer_type", choices=transformer_types
    )
    print(trial.params)

    # Setup model
    transform_dataset_dir = transform_input_dir / "input"
    transform_transformer_dir = transform_dataset_dir / transformer_type
    x_transformers = TData().load(
        directory=transform_transformer_dir,
        features=in_features,
        verbose=0,
    )
    transform_dataset_dir = transform_output_dir / "output"
    transform_transformer_dir = transform_dataset_dir / transformer_type
    y_transformers = TData().load(
        directory=transform_transformer_dir,
        features=out_features,
        verbose=0,
    )

    model = TransferModel(
        input_size=in_features.size,
        output_size=out_features.size,
        dropout_rate=dropout_rate,
        hidden_sizes=[hidden_size] * n_linear,
        input_features=in_features,
        output_features=out_features,
        input_transformers=x_transformers.transformers,
        output_transformers=y_transformers.transformers,
        gpu=gpu,
    )
    # print(model)

    # Setup trainer
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(params=model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer=optimizer,
        base_lr=learning_rate * 1e-1,
        max_lr=learning_rate * 1e1,
        step_size_up=nepochs // 3,
        cycle_momentum=False,
    )

    trainer = BatchModelTrainer(
        model=model,
        sample_size=sample_size,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        gpu=gpu,
    )
    # print(trainer)

    # Setup data
    trial_xs = {}
    trial_samples = {}
    trial_ytrues = {}

    for subset in xs.keys():
        x = xs[subset]
        ytrue = ytrues[subset]
        sample = samples[subset]

        trial_size = int(len(sample) * trial_fraction)
        choice = np.random.choice(sample, size=trial_size)
        selection = np.isin(sample, choice)

        x = x[selection, :]
        sample = sample[selection]
        ytrue = ytrue[selection, :]

        x = trainer.transfrom(tensor=x, features=in_features, dataset="input")

        if subset != "test":
            ytrue = trainer.transfrom(
                tensor=ytrue, features=out_features, dataset="output"
            )

        trial_xs[subset] = x
        trial_samples[subset] = sample
        trial_ytrues[subset] = ytrue

    # Run trainer
    _, best_model = trainer.run(
        nepochs=nepochs,
        train_x=trial_xs["train"],
        train_ytrue=trial_ytrues["train"],
        train_samples=trial_samples["train"],
        validate_x=trial_xs["validate"],
        validate_ytrue=trial_ytrues["validate"],
        validate_samples=trial_samples["validate"],
        verbose=0,
    )

    # Setup predicter
    predicter = BatchModelPredicter(model=best_model, sample_size=128, gpu=gpu)
    # print(predicter)

    # Run predicter
    trial_y = predicter.run(
        x=trial_xs["test"], samples=trial_samples["test"], verbose=0
    )

    # Transform predictions
    trial_y = predicter.detransform(
        tensor=trial_y, features=out_features, dataset="output"
    )

    transformers = {}
    for feature_index, feature in enumerate(out_features):
        trial_ytrue_feature = trial_ytrues["test"][..., feature_index]
        trial_y_feature = trial_y[..., feature_index]

        transformer = StandardTransformer()
        transformer.fit(data=trial_ytrue_feature)
        transformers[feature] = transformer

        trial_ytrue_feature = transformer.transform(data=trial_ytrue_feature)
        trial_y_feature = transformer.transform(data=trial_y_feature)

        trial_ytrues["test"][..., feature_index] = trial_ytrue_feature
        trial_y[..., feature_index] = trial_y_feature

    # Compare predictions
    loss_fn = nn.MSELoss()
    performance = loss_fn(trial_y, trial_ytrues["test"])
    return performance.item()

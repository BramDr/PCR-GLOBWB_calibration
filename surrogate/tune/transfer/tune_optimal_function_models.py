import pathlib as pl
import functools as ft
import pandas as pd
import numpy as np
import torch
import optuna as op

from utils.data.AMData import AMData
from tune.utils.transfer_objective import transfer_objective

input_dir = pl.Path("../../setup/input/transfer")
setup_dir = pl.Path("../../setup/transfer/saves")
transform_dir = pl.Path("../../transform/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
ninittrials = 64
ntrials = 32

nepochs = 60
sample_sizes = [2, 16, 32, 64, 128, 256]
n_linears = [1, 2, 3]
hidden_sizes = [126, 256, 512]
dropout_rates = [0.15, 0.25, 0.5, 0.75, 0.85]
learning_rates = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
transformer_types = [
    "standard",
    "log_standard",
    "sqrt_standard",
    "curt_standard",
    "sq_standard",
    "cu_standard",
]

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

subset = "train"
setup_subset_dir = setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

xs = {}
sampless = {}
subsets = ["train", "validate", "test"]
for subset in subsets:
    setup_subset_dir = setup_dir / subset
    setup_dataset_dir = setup_subset_dir / "input"
    data = AMData().load(directories=[setup_dataset_dir], features=in_features)
    x = torch.from_numpy(data.array)
    samples = torch.from_numpy(data.meta["samples"])
    xs[subset] = x
    sampless[subset] = samples

storage_out = out_dir / "optimization.db"
storage_out.parent.mkdir(parents=True, exist_ok=True)
storage = op.storages.RDBStorage(url=f"sqlite:///{storage_out.as_posix()}")

init_storage = out_dir / "initialization.db"
init_storage = op.storages.RDBStorage(
    url=f"sqlite:///{init_storage.as_posix()}"
)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    study_name = f"{function}"
    init_study = op.load_study(study_name=study_name, storage=init_storage)

    trials = init_study.get_trials(deepcopy=False)
    trials = [t for t in trials if t.number < ninittrials]
    if len(trials) != ninittrials:
        raise ValueError(
            f"Expected {ninittrials} trials, " f"but got {len(trials)} trials."
        )

    study_sampler = op.samplers.TPESampler()
    study_pruner = op.pruners.NopPruner()
    try:
        study = op.load_study(
            study_name=study_name,
            storage=storage,
            sampler=study_sampler,
            pruner=study_pruner,
        )
    except KeyError:
        study = op.create_study(
            study_name=study_name,
            storage=storage,
            sampler=study_sampler,
            pruner=study_pruner,
            direction="minimize",
        )
        study.add_trials(trials)

    completed = study.get_trials(states=[op.trial.TrialState.COMPLETE])
    ncompleted = len(completed)
    if ncompleted >= ntrials + ninittrials:
        print(f"Already completed {ncompleted} trials.")
        continue

    ytrues = {}
    subsets = ["train", "validate", "test"]
    for subset in subsets:
        setup_subset_dir = setup_dir / subset
        setup_functions_dir = setup_subset_dir / functions_subdir
        setup_function_dir = setup_functions_dir / function
        setup_dataset_dir = setup_function_dir / "output"
        data = AMData().load(
            directories=[setup_dataset_dir], features=out_features
        )
        ytrue = torch.from_numpy(data.array)
        ytrues[subset] = ytrue

    transform_functions_dir = transform_dir / functions_subdir
    transform_function_dir = transform_functions_dir / function
    study_objective = ft.partial(
        transfer_objective,
        in_features=in_features,
        out_features=out_features,
        xs=xs,
        ytrues=ytrues,
        samples=sampless,
        transform_input_dir=transform_dir,
        transform_output_dir=transform_function_dir,
        sample_sizes=sample_sizes,
        n_linears=n_linears,
        hidden_sizes=hidden_sizes,
        dropout_rates=dropout_rates,
        learning_rates=learning_rates,
        transformer_types=transformer_types,
        nepochs=nepochs,
    )

    study.optimize(
        study_objective, n_trials=ntrials + ninittrials - ncompleted
    )

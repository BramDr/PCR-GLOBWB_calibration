import pathlib as pl
import sys

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from train.utils.TSRModelTrainer import TSRModelTrainer
from utils.load_data.load_transformers import load_transformers
from utils.load_data.load_tensors import load_tensors
from utils.load_data.load_ancillary import load_ancillary

perturbation_factors = [0.1, 0.25, 0.5, 0.75, 0.9]

prepare_dir = pl.Path("../../prepare/worldwide/saves")
input_dir = pl.Path("../../setup/input/transfer")
transfer_setup_dir = pl.Path("../../setup/worldwide/transfer/saves")
landsurface_setup_dir = pl.Path("../../setup/worldwide/landsurface/saves")
routing_setup_dir = pl.Path("../../setup/worldwide/routing/saves")
landsurface_train_dir = pl.Path("../../train/landsurface/saves")
routing_train_dir = pl.Path("../../train/routing/saves")
landsurface_predict_dir = pl.Path(
    "../../predict/worldwide_perturbed/surrogate/landsurface/saves"
)
routing_predict_dir = pl.Path(
    "../../predict/worldwide_perturbed/surrogate/routing/saves"
)
transform_dir = pl.Path("../../transform/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
perturbations_subdir = pl.Path("perturbations")
gpu = 0
seed = 19920223
nepochs = 30
step_size_up = 5

sample_size = 32
sequence_size = 256
n_linear = 2
hidden_size = 512
dropout_rate = 0.6
learning_rate = 1e-4
transformer_type = "standard"

landsurface_ytrue_features = [
    "evapotranspiration",
    "upper_storage_anomaly",
    "total_water_thickness_anomaly",
    "snow_water_equivalent_active",
]
routing_ytrue_features = ["discharge_flux"]

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

subset = "train"
setup_subset_dir = landsurface_setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

# Tasks: one per function and perturbation factor (ordered by function)
tasks = [
    (function, factor)
    for function in functions
    for factor in perturbation_factors
]
print(f"tasks: {len(tasks)}")

# Optionally select a single task (e.g. a SLURM array task)
if sys.argv[0] == pl.Path(__file__).name and len(sys.argv) > 1:
    task_index = int(sys.argv[1])
    tasks = [tasks[task_index]]
    print(f"task_index: {task_index}, task: {tasks[0]}")

# Load landsurface model
landsurface_model = SurrogateModel.load(
    save_dir=landsurface_train_dir,
    gpu=gpu,
)
for param in landsurface_model.parameters():
    param.requires_grad = False

# Load routing model
routing_model = SurrogateModel.load(
    save_dir=routing_train_dir,
    gpu=gpu,
)
for param in routing_model.parameters():
    param.requires_grad = False

# Load details
detailss = load_ancillary(prepare_dir=prepare_dir)

# Load x transformers
x_transformers = load_transformers(
    transform_dir=transform_dir,
    dataset="input",
    transformer_type=transformer_type,
    features=in_features,
)

# Load y transformers
y_transformers = load_transformers(
    transform_dir=transform_dir,
    dataset="output",
    transformer_type=transformer_type,
    features=out_features,
)

task_functions = list(dict.fromkeys(f for f, _ in tasks))
function = task_functions[0]
for function in task_functions:
    print(f"function: {function}")
    function_factors = [p for f, p in tasks if f == function]

    all_exists = True
    for factor in function_factors:
        out_functions_dir = out_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_perturbations_dir = out_function_dir / perturbations_subdir
        out_perturbation_dir = out_perturbations_dir / f"{factor:.2f}"
        state_out = out_perturbation_dir / "state_dict.pt"
        meta_out = out_perturbation_dir / "model_meta.pkl"
        if not state_out.exists() or not meta_out.exists():
            all_exists = False
            break
    if all_exists:
        print("exists, skipping")
        continue

    # Load transfer x data
    transfer_xs, _ = load_tensors(
        setup_dir=transfer_setup_dir,
        dataset="input",
        features=in_features,
        transformers=x_transformers,
        function=function,
    )

    # Load landsurface x data
    landsurface_xs, _ = load_tensors(
        setup_dir=landsurface_setup_dir,
        dataset="input",
        features=landsurface_model.input_features,
        transformers=landsurface_model.input_transformers,
        function=function,
    )

    # Load routing x data
    routing_xs, _ = load_tensors(
        setup_dir=routing_setup_dir,
        dataset="input",
        features=routing_model.input_features,
        transformers=routing_model.input_transformers,
        function=function,
    )

    factor = function_factors[0]
    for factor in function_factors:
        print(f"factor: {factor}")

        out_functions_dir = out_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_perturbations_dir = out_function_dir / perturbations_subdir
        out_perturbation_dir = out_perturbations_dir / f"{factor:.2f}"
        state_out = out_perturbation_dir / "state_dict.pt"
        meta_out = out_perturbation_dir / "model_meta.pkl"
        if state_out.exists() and meta_out.exists():
            print("exists, skipping")
            continue

        # Load landsurface ytrue data
        landsurface_ytrue_transformers = {
            k: landsurface_model.output_transformers[k]
            for k in landsurface_ytrue_features
        }
        landsurface_ytrues, _ = load_tensors(
            setup_dir=landsurface_predict_dir,
            dataset="output",
            features=landsurface_ytrue_features,
            transformers=landsurface_ytrue_transformers,
            function=function,
            perturbation=f"{factor:.2f}",
        )

        # Load routing ytrue data
        routing_ytrue_transformers = {
            k: routing_model.output_transformers[k]
            for k in routing_ytrue_features
        }
        routing_ytrues, _ = load_tensors(
            setup_dir=routing_predict_dir,
            dataset="output",
            features=routing_ytrue_features,
            transformers=routing_ytrue_transformers,
            function=function,
            perturbation=f"{factor:.2f}",
        )

        # Setup model
        transfer_model = TransferModel(
            input_size=in_features.size,
            output_size=out_features.size,
            dropout_rate=dropout_rate,
            hidden_sizes=[hidden_size] * n_linear,
            input_features=in_features,
            output_features=out_features,
            input_transformers=x_transformers,
            output_transformers=y_transformers,
            gpu=gpu,
            seed=seed,
        )

        # Setup loss, optimizer and scheduler
        loss_fn = nn.MSELoss()
        optimizer = optim.Adam(
            params=transfer_model.parameters(), lr=learning_rate
        )
        scheduler = optim.lr_scheduler.CyclicLR(
            optimizer=optimizer,
            base_lr=learning_rate * 1e-1,
            max_lr=learning_rate * 1e1,
            step_size_up=step_size_up,
            cycle_momentum=False,
        )

        # Setup trainer
        trainer = TSRModelTrainer(
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            sample_size=sample_size,
            sequence_size=sequence_size,
            gpu_sample_size=512,
            spinup_steps=4,
            derive_discharge=True,
            integrate_surrogate=True,
            integrate_transfer=True,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            landsurface_ytrue_features=landsurface_ytrue_features,
            routing_ytrue_features=routing_ytrue_features,
            gpu=gpu,
        )

        # Train
        (
            best_loss,
            best_model,
        ) = trainer.run(
            nepochs=nepochs,
            train_transfer_x=transfer_xs["train"],
            train_landsurface_x=landsurface_xs["train"],
            train_routing_x=routing_xs["train"],
            train_landsurface_ytrue=landsurface_ytrues["train"],
            train_routing_ytrue=routing_ytrues["train"],
            train_details=detailss["train"],
            validate_transfer_x=transfer_xs["validate"],
            validate_landsurface_x=landsurface_xs["validate"],
            validate_routing_x=routing_xs["validate"],
            validate_landsurface_ytrue=landsurface_ytrues["validate"],
            validate_routing_ytrue=routing_ytrues["validate"],
            validate_details=detailss["validate"],
            verbose=1,
        )
        print(f"best_loss: {best_loss}")

        # Store
        best_model.save(out_perturbation_dir)

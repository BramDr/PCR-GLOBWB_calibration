import pathlib as pl
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from train.utils.OrderedTSRModelTrainer import OrderedTSRModelTrainer
from utils.load_data.load_stations_ancillary import load_stations_ancillary
from utils.load_data.load_transformers import load_transformers
from utils.load_data.load_stations_tensors import load_stations_tensors

nrepeats = 8
repeats = [i for i in range(nrepeats)]
if sys.argv[0] == pl.Path(__file__).name and len(sys.argv) > 1:
    selected_repeat = sys.argv[1]
    print(f"selected_repeat: {selected_repeat}")
    repeats = [int(selected_repeat)]

prepare_dir = pl.Path("../../prepare/subbasins/saves")
input_dir = pl.Path("../../setup/input/transfer")
transfer_setup_dir = pl.Path("../../setup/outflows/transfer/saves")
landsurface_setup_dir = pl.Path("../../setup/outflows/landsurface/saves")
routing_setup_dir = pl.Path("../../setup/outflows/routing/saves")
landsurface_train_dir = pl.Path("../../train/landsurface/saves")
routing_train_dir = pl.Path("../../train/routing/saves")
routing_predict_dir = pl.Path("../../predict/outflows/surrogate/routing/saves")
transform_dir = pl.Path("../../transform/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
repeats_subdir = pl.Path("repeats")
gpu = 0
seed = 19920223
nepochs = 30
step_size_up = 5

sample_size = 32
sequence_size = 126
n_linear = 2
hidden_size = 512
dropout_rate = 0.6
learning_rate = 1e-4
transformer_type = "standard"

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

if len(sys.argv) > 2:
    functions = [functions[int(sys.argv[2])]]
    print(f"selected_function: {functions[0]}")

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
stationss, nsampless, detailss = load_stations_ancillary(
    prepare_dir=prepare_dir
)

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

function = functions[0]
for function in functions:
    print(f"function: {function}")

    all_exist = True
    for repeat in repeats:
        state_out = (
            out_dir
            / functions_subdir
            / function
            / repeats_subdir
            / str(repeat)
            / "state_dict.pt"
        )
        model_out = (
            out_dir
            / functions_subdir
            / function
            / repeats_subdir
            / str(repeat)
            / "model_meta.pkl"
        )
        if not state_out.exists() or not model_out.exists():
            all_exist = False
            break
    if all_exist:
        print("all exists, skipping")
        continue

    # Load transfer x data
    transfer_xs, _ = load_stations_tensors(
        setup_dir=transfer_setup_dir,
        dataset="input",
        features=in_features,
        transformers=x_transformers,
        function=function,
        stationss=stationss,
    )

    # Load landsurface x data
    landsurface_xs, _ = load_stations_tensors(
        setup_dir=landsurface_setup_dir,
        dataset="input",
        features=landsurface_model.input_features,
        transformers=landsurface_model.input_transformers,
        function=function,
        stationss=stationss,
    )

    # Load routing x data
    routing_xs, _ = load_stations_tensors(
        setup_dir=routing_setup_dir,
        dataset="input",
        features=routing_model.input_features,
        transformers=routing_model.input_transformers,
        function=function,
        stationss=stationss,
    )

    # Load routing ytrue data
    ytrue_transformers = {
        k: routing_model.output_transformers[k] for k in routing_ytrue_features
    }
    ytrues, _ = load_stations_tensors(
        setup_dir=routing_predict_dir,
        dataset="output",
        features=routing_ytrue_features,
        transformers=ytrue_transformers,
        function=function,
        stationss=stationss,
    )
    for subset, ytrue_list in ytrues.items():
        details = detailss[subset]
        orders_list = details["orders"]
        ytrue_out_list = []
        for orders, ytrue in zip(orders_list, ytrue_list):
            max_order = torch.max(orders)
            max_selection = orders == max_order
            assert max_selection.sum() == 1
            ytrue = ytrue[..., max_selection, :]
            ytrue_out_list.append(ytrue)
        ytrues[subset] = ytrue_out_list

    repeat = 0
    for repeat in repeats:
        print(f"repeat: {repeat}, seed: {seed + repeat + 1}")

        state_out = (
            out_dir
            / functions_subdir
            / function
            / repeats_subdir
            / str(repeat)
            / "state_dict.pt"
        )
        model_out = (
            out_dir
            / functions_subdir
            / function
            / repeats_subdir
            / str(repeat)
            / "model_meta.pkl"
        )
        if state_out.exists() and model_out.exists():
            print("exists, skipping")
            continue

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
            seed=seed + repeat + 1,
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
        trainer = OrderedTSRModelTrainer(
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
            transfer_order=True,
            loss_fn=loss_fn,
            optimizer=optimizer,
            scheduler=scheduler,
            gpu=gpu,
            seed=seed + repeat + 1,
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
            train_ytrue=ytrues["train"],
            train_detailss=detailss["train"],
            validate_transfer_x=transfer_xs["validate"],
            validate_landsurface_x=landsurface_xs["validate"],
            validate_routing_x=routing_xs["validate"],
            validate_ytrue=ytrues["validate"],
            validate_detailss=detailss["validate"],
            verbose=1,
        )
        print(f"best_loss: {best_loss}")

        # Store
        out_functions_dir = out_dir / functions_subdir
        out_function_dir = out_functions_dir / function
        out_repeats_dir = out_function_dir / repeats_subdir
        out_repeat_dir = out_repeats_dir / str(repeat)
        best_model.save(out_repeat_dir)

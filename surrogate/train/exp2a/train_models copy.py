import pathlib as pl

import numpy as np
import pandas as pd
import torch.nn as nn
import torch.optim as optim

from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from train.utils.TSRModelDataTrainer import TSRModelDataTrainer
from train.utils.load_transformers import load_transformers
from predict.utils.load_directories import load_directories
from train.worldwide.utils.load_ancillary import load_ancillary
from utils.load_data.ListDataLoader import ListDataLoader
from utils.load_data.DirectoryDataLoader import DirectoryDataLoader
from utils.load_data.TensorDataLoader import TensorDataLoader
from utils.load_data.ThreadPrefetcher import ThreadPrefetcher

import torch

torch.manual_seed(19920223)

prepare_dir = pl.Path("../../prepare/worldwide/saves")
input_dir = pl.Path("../../setup/input/transfer")
transfer_setup_dir = pl.Path("../../setup/worldwide/transfer/saves")
landsurface_setup_dir = pl.Path("../../setup/worldwide/landsurface/saves")
routing_setup_dir = pl.Path("../../setup/worldwide/routing/saves")
landsurface_train_dir = pl.Path("../../train/landsurface/saves")
routing_train_dir = pl.Path("../../train/routing/saves")
landsurface_predict_dir = pl.Path("../../predict/worldwide/surrogate/landsurface/saves")
routing_predict_dir = pl.Path("../../predict/worldwide/surrogate/routing/saves")
transform_dir = pl.Path("../../transform/transfer/saves")
out_dir = pl.Path("saves")
functions_subdir = pl.Path("functions")
gpu = 0
seed = 19920223
nepochs = 30
step_size_up = 5
nslices = 5

sample_size = 32
sequence_size = 256
n_linear = 2
hidden_size = 512
dropout_rate = 0.4
learning_rate = 1e-4
transformer_type = "standard"

in_features_file = input_dir / "features_input.csv"
in_features = pd.read_csv(in_features_file, na_filter=False)
in_features = in_features.replace({np.nan: ""})
in_features = in_features["feature"].to_numpy(dtype=str)

out_features_file = input_dir / "features_output.csv"
out_features = pd.read_csv(out_features_file, na_filter=False)
out_features = out_features.replace({np.nan: ""})
out_features = out_features["feature"].to_numpy(dtype=str)

subset = "train"
setup_subset_dir = transfer_setup_dir / subset
setup_functions_dir = setup_subset_dir / functions_subdir
functions = [d.stem for d in setup_functions_dir.iterdir() if d.is_dir()]
functions = sorted(functions)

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

# Load slices
samples_slicess = {}
for subset in detailss.keys():
    details = detailss[subset]
    nsamples = len(details["samples"])
    nsamples_per_slice = nsamples // (nslices - 1)
    samples_slices = []
    for s in range(0, nsamples, nsamples_per_slice):
        samples_slice = slice(s, s + nsamples_per_slice)
        samples_slices.append(samples_slice)
    samples_slicess[subset] = samples_slices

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

# Load transfer x data
transfer_x_directory = load_directories(
    setup_dir=transfer_setup_dir,
    dataset="input",
)

function = functions[0]
for function in functions:
    print(f"function: {function}")

    # Load landsurface x data
    landsurface_x_directory = load_directories(
        setup_dir=landsurface_setup_dir,
        dataset="input",
        function=function,
    )

    # Load routing x data
    routing_x_directory = load_directories(
        setup_dir=routing_setup_dir,
        dataset="input",
        function=function,
    )

    # Load landsurface ytrue data
    landsurface_ytrue_directory = load_directories(
        setup_dir=landsurface_predict_dir,
        dataset="output",
        function=function,
    )

    # Load routing ytrue data
    routing_ytrue_directory = load_directories(
        setup_dir=routing_predict_dir,
        dataset="output",
        function=function,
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
    optimizer = optim.Adam(params=transfer_model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer=optimizer,
        base_lr=learning_rate * 1e-1,
        max_lr=learning_rate * 1e1,
        step_size_up=step_size_up,
        cycle_momentum=False,
    )

    # Setup trainer
    trainer = TSRModelDataTrainer(
        transfer_model=transfer_model,
        landsurface_model=landsurface_model,
        routing_model=routing_model,
        sample_size=sample_size,
        sequence_size=sequence_size,
        spinup_steps=1,
        derive_discharge=True,
        integrate_surrogate=True,
        integrate_transfer=True,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        gpu=gpu,
    )

    # Train
    nepochs = nepochs
    transfer_x_features = in_features.tolist()
    transfer_x_transformers = x_transformers.values()
    landsurface_x_features = landsurface_model.input_features
    landsurface_x_transformers = landsurface_model.input_transformers.values()
    landsurface_ytrue_features = landsurface_model.output_features
    landsurface_ytrue_transformers = landsurface_model.output_transformers.values()
    routing_x_features = routing_model.input_features
    routing_x_transformers = routing_model.input_transformers.values()
    routing_ytrue_features = routing_model.output_features
    routing_ytrue_transformers = routing_model.output_transformers.values()
    train_transfer_x_directory = transfer_x_directory["train"]
    train_landsurface_x_directory = landsurface_x_directory["train"]
    train_landsurface_ytrue_directory = landsurface_ytrue_directory["train"]
    train_routing_x_directory = routing_x_directory["train"]
    train_routing_ytrue_directory = routing_ytrue_directory["train"]
    train_details = detailss["train"]
    train_samples_slices = samples_slicess["train"]
    validate_transfer_x_directory = transfer_x_directory["validate"]
    validate_landsurface_x_directory = landsurface_x_directory["validate"]
    validate_landsurface_ytrue_directory = landsurface_ytrue_directory["validate"]
    validate_routing_x_directory = routing_x_directory["validate"]
    validate_routing_ytrue_directory = routing_ytrue_directory["validate"]
    validate_details = detailss["validate"]
    validate_samples_slices = samples_slicess["validate"]
    transfer_recusive = False
    landsurface_recusive = True
    routing_recusive = True
    verbose = 2

    if train_samples_slices is not None:
        train_details = {
            k: ListDataLoader(
                list=[v[s] for s in train_samples_slices],
                shuffle=True,
            )
            for k, v in train_details.items()
        }

    data_loader = DirectoryDataLoader(
        directories=[train_transfer_x_directory],
        features=transfer_x_features,
        samples_slices=train_samples_slices,
        recursive=transfer_recusive,
        shuffle=True,
    )
    tensor_loader = TensorDataLoader(
        data_loader=data_loader,
        transformers=transfer_x_transformers,
    )
    tensor_loader = ThreadPrefetcher(loader=tensor_loader)
    train_transfer_x = tensor_loader

    data_loader = DirectoryDataLoader(
        directories=[train_landsurface_x_directory],
        features=landsurface_x_features,
        samples_slices=train_samples_slices,
        recursive=landsurface_recusive,
        shuffle=True,
    )
    tensor_loader = TensorDataLoader(
        data_loader=data_loader,
        transformers=landsurface_x_transformers,
    )
    tensor_loader = ThreadPrefetcher(loader=tensor_loader)
    train_landsurface_x = tensor_loader

    data_loader = DirectoryDataLoader(
        directories=[train_routing_x_directory],
        features=routing_x_features,
        samples_slices=train_samples_slices,
        recursive=routing_recusive,
        shuffle=True,
    )
    tensor_loader = TensorDataLoader(
        data_loader=data_loader,
        transformers=routing_x_transformers,
    )
    tensor_loader = ThreadPrefetcher(loader=tensor_loader)
    train_routing_x = tensor_loader

    data_loader = DirectoryDataLoader(
        directories=[train_landsurface_ytrue_directory],
        features=landsurface_ytrue_features,
        samples_slices=train_samples_slices,
        recursive=landsurface_recusive,
        shuffle=True,
    )
    tensor_loader = TensorDataLoader(
        data_loader=data_loader,
        transformers=landsurface_ytrue_transformers,
    )
    tensor_loader = ThreadPrefetcher(loader=tensor_loader)
    train_landsurface_ytrue = tensor_loader

    data_loader = DirectoryDataLoader(
        directories=[train_routing_ytrue_directory],
        features=routing_ytrue_features,
        samples_slices=train_samples_slices,
        recursive=routing_recusive,
        shuffle=True,
    )
    tensor_loader = TensorDataLoader(
        data_loader=data_loader,
        transformers=routing_ytrue_transformers,
    )
    tensor_loader = ThreadPrefetcher(loader=tensor_loader)
    train_routing_ytrue = tensor_loader

    if validate_details is not None:
        if validate_samples_slices is not None:
            validate_details = {
                k: ListDataLoader(list=[v[s] for s in validate_samples_slices])
                for k, v in validate_details.items()
            }

    validate_transfer_x = None
    validate_landsurface_x = None
    validate_routing_x = None
    validate_landsurface_ytrue = None
    validate_routing_ytrue = None
    if validate_transfer_x_directory is not None:
        data_loader = DirectoryDataLoader(
            directories=[validate_transfer_x_directory],
            features=transfer_x_features,
            samples_slices=validate_samples_slices,
            recursive=transfer_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=transfer_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        validate_transfer_x = tensor_loader

    if validate_landsurface_x_directory is not None:
        data_loader = DirectoryDataLoader(
            directories=[validate_landsurface_x_directory],
            features=landsurface_x_features,
            samples_slices=validate_samples_slices,
            recursive=landsurface_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        validate_landsurface_x = tensor_loader

    if validate_routing_x_directory is not None:
        data_loader = DirectoryDataLoader(
            directories=[validate_routing_x_directory],
            features=routing_x_features,
            samples_slices=validate_samples_slices,
            recursive=routing_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_x_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        validate_routing_x = tensor_loader

    if validate_landsurface_ytrue_directory is not None:
        data_loader = DirectoryDataLoader(
            directories=[validate_landsurface_ytrue_directory],
            features=landsurface_ytrue_features,
            samples_slices=validate_samples_slices,
            recursive=landsurface_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=landsurface_ytrue_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        validate_landsurface_ytrue = tensor_loader

    if validate_routing_ytrue_directory is not None:
        data_loader = DirectoryDataLoader(
            directories=[validate_routing_ytrue_directory],
            features=routing_ytrue_features,
            samples_slices=validate_samples_slices,
            recursive=routing_recusive,
        )
        tensor_loader = TensorDataLoader(
            data_loader=data_loader,
            transformers=routing_ytrue_transformers,
        )
        tensor_loader = ThreadPrefetcher(loader=tensor_loader)
        validate_routing_ytrue = tensor_loader

    for i in range(2):

        print("TRAIN")
        train_transfer_x_iter = iter(train_transfer_x)
        train_landsurface_x_iter = iter(train_landsurface_x)
        train_routing_x_iter = iter(train_routing_x)
        train_landsurface_ytrue_iter = iter(train_landsurface_ytrue)
        train_routing_ytrue_iter = iter(train_routing_ytrue)
        train_details_iter = {k: iter(v) for k, v in train_details.items()}

        print(f"Epoch {i} out of {nepochs}")
        print(
            "train lengths: ",
            len(train_transfer_x),
            len(train_landsurface_x),
            len(train_routing_x),
            len(train_landsurface_ytrue),
            len(train_routing_ytrue),
            {k: len(v) for k, v in train_details.items()},
        )

        for j in range(len(train_transfer_x)):
            batch_transfer_x = next(train_transfer_x_iter)
            batch_landsurface_x = next(train_landsurface_x_iter)
            batch_routing_x = next(train_routing_x_iter)
            batch_landsurface_ytrue = next(train_landsurface_ytrue_iter)
            batch_routing_ytrue = next(train_routing_ytrue_iter)
            batch_details = {k: next(v) for k, v in train_details_iter.items()}

        print("VALIDATE")
        validate_transfer_x_iter = iter(validate_transfer_x)
        validate_landsurface_x_iter = iter(validate_landsurface_x)
        validate_routing_x_iter = iter(validate_routing_x)
        validate_landsurface_ytrue_iter = iter(validate_landsurface_ytrue)
        validate_routing_ytrue_iter = iter(validate_routing_ytrue)
        validate_details_iter = (
            {k: iter(v) for k, v in validate_details.items()}
            if validate_details is not None
            else None
        )
        print(
            "validate lengths: ",
            len(validate_transfer_x),
            len(validate_landsurface_x),
            len(validate_routing_x),
            len(validate_landsurface_ytrue),
            len(validate_routing_ytrue),
            {k: len(v) for k, v in validate_details.items()},
        )

        for j in range(len(validate_transfer_x)):
            batch_validate_transfer_x = next(validate_transfer_x_iter)
            batch_validate_landsurface_x = next(validate_landsurface_x_iter)
            batch_validate_routing_x = next(validate_routing_x_iter)
            batch_validate_landsurface_ytrue = next(validate_landsurface_ytrue_iter)
            batch_validate_routing_ytrue = next(validate_routing_ytrue_iter)
            batch_validate_details = {
                k: next(v) for k, v in validate_details_iter.items()
            }

    raise ValueError("stop")

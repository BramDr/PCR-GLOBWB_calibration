import pathlib as pl
import functools as ft

import numpy as np
import pandas as pd
import torch.multiprocessing as tmp

from nn.TransferModel import TransferModel
from nn.SurrogateModel import SurrogateModel
from train.utils.OrderedTSRModelDataCombinedTrainer import (
    OrderedTSRModelDataCombinedTrainer,
)
from train.subbasins.utils.load_ancillary import load_ancillary
from train.subbasins.utils.load_directories import load_directories
from train.subbasins.utils.load_transformers import load_transformers
from train.subbasins.utils.subset_rank_values import (
    subset_rank_stations,
    subset_rank_detailsss,
)
from train.subbasins.utils.train_model_distributed import (
    train_model_distributed,
)

if __name__ == "__main__":
    prepare_dir = pl.Path("../../../prepare/subbasins/saves")
    input_dir = pl.Path("../../../setup/input/transfer")
    transfer_setup_dir = pl.Path(
        "../../../setup/subbasins/transfer_combined/saves"
    )
    landsurface_setup_dir = pl.Path(
        "../../../setup/subbasins/landsurface_combined/saves"
    )
    routing_setup_dir = pl.Path(
        "../../../setup/subbasins/routing_combined/saves"
    )
    landsurface_train_dir = pl.Path("../../../train/landsurface/saves")
    routing_train_dir = pl.Path("../../../train/routing/saves")
    transform_dir = pl.Path("../../../transform/transfer/saves")
    out_dir = pl.Path("saves")
    functions_subdir = pl.Path("functions")
    seed = 19920223
    nepochs = 30
    nepochs = 1
    step_size_up = 5
    world_size = 1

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

    functions = ["lin_lin"]

    # Load landsurface model
    landsurface_model = SurrogateModel.load(
        save_dir=landsurface_train_dir,
        gpu=-1,
    )
    for param in landsurface_model.parameters():
        param.requires_grad = False

    # Load routing model
    routing_model = SurrogateModel.load(
        save_dir=routing_train_dir,
        gpu=-1,
    )
    for param in routing_model.parameters():
        param.requires_grad = False

    # Load details
    stationss, detailsss = load_ancillary(prepare_dir=prepare_dir)

    # For testing: only use first station
    test_index = 0
    stationss = {k: [v[test_index]] for k, v in stationss.items()}
    detailsss = {
        k: {
            k: {list(v.keys())[test_index]: list(v.values())[test_index]}
            for k, v in v.items()
        }
        for k, v in detailsss.items()
    }

    # Load transfer x directories
    transfer_x_directories = load_directories(
        setup_dir=transfer_setup_dir,
        dataset="input",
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

        # Load landsurface x directories
        landsurface_x_directories = load_directories(
            setup_dir=landsurface_setup_dir,
            dataset="input",
            function=function,
        )

        # Load routing x directories
        routing_x_directories = load_directories(
            setup_dir=routing_setup_dir,
            dataset="input",
            function=function,
        )

        # Load ytrue directories
        ytrue_directories = load_directories(
            setup_dir=routing_setup_dir,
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
            seed=seed,
            gpu=-1,
        )

        # Setup trainer function
        trainer_fn = ft.partial(
            OrderedTSRModelDataCombinedTrainer,
            sample_size=sample_size,
            sequence_size=sequence_size,
            spinup_steps=1,
            derive_discharge=True,
            integrate_surrogate=True,
            integrate_transfer=True,
            transfer_order=True,
        )

        # Setup run kwargs
        run_kwargs = dict(
            nepochs=nepochs,
            transfer_x_features=in_features,
            landsurface_x_features=landsurface_model.input_features,
            routing_x_features=routing_model.input_features,
            ytrue_features=["discharge_flux"],
            transfer_x_transformers=list(x_transformers.values()),
            landsurface_x_transformers=list(
                landsurface_model.input_transformers.values()
            ),
            routing_x_transformers=list(
                routing_model.input_transformers.values()
            ),
            ytrue_transformers=[
                routing_model.output_transformers["discharge_flux"]
            ],
            train_transfer_x_directories=transfer_x_directories["train"],
            train_landsurface_x_directories=landsurface_x_directories["train"],
            train_ytrue_directories=ytrue_directories["train"],
            train_routing_x_directories=routing_x_directories["train"],
            validate_transfer_x_directories=transfer_x_directories["validate"],
            validate_landsurface_x_directories=landsurface_x_directories[
                "validate"
            ],
            validate_ytrue_directories=ytrue_directories["validate"],
            validate_routing_x_directories=routing_x_directories["validate"],
        )

        # Setup ranked run kwargs
        ranked_run_kwargs = {}

        rank = 0
        for rank in range(world_size):
            rank_stationss = subset_rank_stations(
                rank=rank,
                world_size=world_size,
                stationss=stationss,
            )
            rank_detailsss = subset_rank_detailsss(
                rank=rank,
                world_size=world_size,
                detailsss=detailsss,
            )
            ranked_run_kwargs[rank] = dict(
                train_stations=rank_stationss["train"],
                train_detailss=rank_detailsss["train"],
                validate_stations=rank_stationss["validate"],
                validate_detailss=rank_detailsss["validate"],
            )

        # Setup out dir
        out_functions_dir = out_dir / functions_subdir
        out_function_dir = out_functions_dir / function

        # Setup submit fn
        submit_fn = ft.partial(
            train_model_distributed,
            transfer_model=transfer_model,
            landsurface_model=landsurface_model,
            routing_model=routing_model,
            trainer_fn=trainer_fn,
            learning_rate=learning_rate,
            step_size_up=step_size_up,
            out_dir=out_function_dir,
            run_kwargs=run_kwargs,
            ranked_run_kwargs=ranked_run_kwargs,
        )

        # Spawn training processes
        tmp.spawn(
            train_model_distributed,
            args=(
                world_size,
                transfer_model,
                landsurface_model,
                routing_model,
                trainer_fn,
                learning_rate,
                step_size_up,
                out_function_dir,
                run_kwargs,
                ranked_run_kwargs,
            ),
            nprocs=world_size,
            join=True,
        )

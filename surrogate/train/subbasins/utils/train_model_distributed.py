import os
import pathlib as pl
from typing import Callable

import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
import torch.nn.parallel as parallel

from nn.IModel import IModel
from utils.train.ITrainer import ITrainer


def train_model_distributed(
    rank: int,
    world_size: int,
    transfer_model: IModel,
    landsurface_model: IModel,
    routing_model: IModel,
    trainer_fn: Callable[[], ITrainer],
    learning_rate: float,
    step_size_up: int,
    out_dir: pl.Path,
    run_kwargs: dict,
    ranked_run_kwargs: dict,
):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # initialize the process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    # Transfer models
    transfer_model = transfer_model.to(rank)
    landsurface_model = landsurface_model.to(rank)
    routing_model = routing_model.to(rank)

    # Make model distributed
    transfer_model_ddp = parallel.DistributedDataParallel(
        transfer_model, device_ids=[rank]
    )
    transfer_model_ddp.input_features = transfer_model.input_features
    transfer_model_ddp.output_features = transfer_model.output_features
    transfer_model_ddp.input_transformers = transfer_model.input_transformers
    transfer_model_ddp.output_transformers = transfer_model.output_transformers
    transfer_model_ddp.save = transfer_model.save

    # Setup loss, optimizer and scheduler
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(
        params=transfer_model_ddp.parameters(), lr=learning_rate
    )
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer=optimizer,
        base_lr=learning_rate * 1e-1,
        max_lr=learning_rate * 1e1,
        step_size_up=step_size_up,
        cycle_momentum=False,
    )

    # Setup trainer
    trainer = trainer_fn(
        transfer_model=transfer_model_ddp,
        landsurface_model=landsurface_model,
        routing_model=routing_model,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        gpu=rank,
    )

    # Run training
    best_loss, best_model = trainer.run(
        **run_kwargs,
        **ranked_run_kwargs[rank],
    )
    print(f"best_loss: {best_loss}")

    # Store the best model
    if rank == 0:
        best_model.save(out_dir)

    # destroy the process group
    dist.destroy_process_group()

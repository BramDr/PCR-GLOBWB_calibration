import os
import contextlib as cl
import pathlib as pl
from typing import Callable, Iterator, Any

import torch
import torch.optim as optim
import torch.optim.lr_scheduler as scheduler
import torch.distributed as dist
import torch.nn.parallel as parallel
import torch.nn.parameter as parameter

from nn.IModel import IModel
from train.utils.IModelTrainer import IModelTrainer


def train_distributed(
    rank: int,
    world_size: int,
    model: IModel,
    optimizer_fn: Callable[[Iterator[parameter.Parameter]], optim.Optimizer],
    scheduler_fn: Callable[[optim.Optimizer], scheduler._LRScheduler],
    trainer_fn: Callable[
        [
            parallel.DistributedDataParallel,
            optim.Optimizer,
            scheduler._LRScheduler,
            int,
            dict[str, IModel],
        ],
        IModelTrainer,
    ],
    out_dir: pl.Path,
    std_out_file: pl.Path | None = pl.Path("stdout_{rank}.out"),
    std_err_file: pl.Path | None = pl.Path("stderr_{rank}.err"),
    models: dict[str, IModel] = {},
    run_kwargs: dict[str, Any] = {},
):

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12355"

    # initialize the process group
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    std_out = None
    if std_out_file is not None:
        std_out_file = pl.Path(str(std_out_file).format(rank=rank))
        std_out = open(std_out_file, "w")
    std_err = None
    if std_err_file is not None:
        std_err_file = pl.Path(str(std_err_file).format(rank=rank))
        std_err = open(std_err_file, "w")

    with cl.redirect_stdout(std_out), cl.redirect_stderr(std_err):

        # Transfer models
        models = {k: v.to(rank) for k, v in models.items()}

        # Make model distributed
        model = model.to(rank)
        model_ddp = parallel.DistributedDataParallel(model)
        model_ddp.input_features = model.input_features
        model_ddp.output_features = model.output_features
        model_ddp.input_transformers = model.input_transformers
        model_ddp.output_transformers = model.output_transformers
        model_ddp.save = model.save

        # Setup optimizer and scheduler
        optimizer = optimizer_fn(model_ddp.parameters())
        scheduler = scheduler_fn(optimizer)

        # Setup trainer
        trainer = trainer_fn(
            model_ddp,
            optimizer,
            scheduler,
            rank,
            models,
        )

        # Run training
        best_loss, best_model = trainer.run(
            **run_kwargs,
        )
        print(f"best_loss: {best_loss}")

        dist.barrier()

        # Store the best model
        if rank == 0:
            best_model.save(out_dir)

    # destroy the process group
    if std_out is not None:
        std_out.close()
    if std_err is not None:
        std_err.close()

    dist.destroy_process_group()

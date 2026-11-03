"""Pretrain the low-level policy on G2D-Pretrain; launch with torchrun, see README "Pretraining"."""
import math
import os
import pathlib

import hydra
import numpy as np
import torch
import torch.distributed as dist
import tqdm
import wandb
from omegaconf import OmegaConf
from termcolor import cprint
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from g2d_policy.common.pytorch_util import dict_apply, optimizer_to
from g2d_policy.model.common.lr_scheduler import get_scheduler
from g2d_policy.workspace import LowLevelWorkspace


class _LossModule(torch.nn.Module):
    """Routes DDP's forward through compute_loss so gradients are synchronized."""
    def __init__(self, policy):
        super().__init__()
        self.policy = policy

    def forward(self, batch):
        return self.policy.compute_loss(batch)


@torch.no_grad()
def validation_loss(model, dataloader, max_batches, device):
    """Mean loss over at most max_batches batches per GPU, averaged over all GPUs."""
    model.eval()
    total = torch.zeros(2, device=device)
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        loss, _ = model.compute_loss(dict_apply(batch, lambda x: x.to(device, non_blocking=True)))
        total += torch.stack([loss, torch.ones_like(loss)])
    model.train()
    dist.all_reduce(total)
    return (total[0] / total[1]).item()


@hydra.main(version_base=None,
            config_path=str(pathlib.Path(__file__).parent.parent.joinpath('g2d_policy', 'config')),
            config_name='pretrain_low_level')
def main(cfg):
    if 'LOCAL_RANK' not in os.environ:
        raise RuntimeError('Launch this script with torchrun (one process per GPU), e.g. '
                           'torchrun --nproc_per_node=1 scripts/pretrain_low_level.py ...')
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = dist.get_rank() == 0
    torch.cuda.set_device(local_rank)

    workspace = LowLevelWorkspace(cfg)
    model = workspace.model

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    val_dataset = dataset.get_validation_dataset()
    sampler = DistributedSampler(dataset, shuffle=True)
    train_dataloader = DataLoader(dataset, sampler=sampler, **cfg.dataloader)
    # Leave the validation sampler at epoch 0 to keep its subset fixed.
    val_sampler = DistributedSampler(val_dataset, shuffle=True, seed=cfg.training.seed)
    val_dataloader = DataLoader(val_dataset, sampler=val_sampler, **cfg.val_dataloader)

    # Share one training-set normalizer across ranks; fine-tuning replaces it with task statistics.
    normalizer = [dataset.get_normalizer(**cfg.training.normalizer) if is_main else None]
    dist.broadcast_object_list(normalizer, src=0)
    normalizer = normalizer[0]
    model.set_normalizer(normalizer)
    if workspace.ema_model is not None:
        workspace.ema_model.set_normalizer(normalizer)

    lr_scheduler = get_scheduler(
        cfg.training.lr_scheduler,
        optimizer=workspace.optimizer,
        num_warmup_steps=cfg.training.lr_warmup_steps,
        num_training_steps=cfg.training.lr_schedule_steps,
    )
    ema = hydra.utils.instantiate(cfg.ema, model=workspace.ema_model) if cfg.training.use_ema else None

    model.to(local_rank)
    if workspace.ema_model is not None:
        workspace.ema_model.to(local_rank)
    optimizer_to(workspace.optimizer, local_rank)
    ddp_model = DDP(_LossModule(model), device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=True, broadcast_buffers=False)

    if is_main:
        wandb_run = wandb.init(dir=str(workspace.output_dir),
                               config=OmegaConf.to_container(cfg, resolve=True), **cfg.logging)
        cprint(f"{len(dataset)} training windows, {dist.get_world_size()} GPUs", 'yellow')

    total_steps = int(cfg.training.num_epochs * len(train_dataloader))
    for epoch in range(math.ceil(cfg.training.num_epochs)):
        sampler.set_epoch(epoch)
        iterator = tqdm.tqdm(train_dataloader, desc=f"Epoch {epoch}", mininterval=cfg.training.tqdm_interval_sec) \
            if is_main else train_dataloader
        train_losses = []
        for batch_idx, batch in enumerate(iterator):
            batch = dict_apply(batch, lambda x: x.to(local_rank, non_blocking=True))
            loss, _ = ddp_model(batch)
            loss.backward()
            workspace.optimizer.step()
            workspace.optimizer.zero_grad()
            lr_scheduler.step()
            if ema is not None:
                ema.step(model)

            train_losses.append(loss.item())
            workspace.global_step += 1
            if is_main:
                wandb_run.log({'train_loss': loss.item(), 'lr': lr_scheduler.get_last_lr()[0]},
                              step=workspace.global_step)
                if workspace.global_step % cfg.training.checkpoint_every_steps == 0:
                    workspace.save_checkpoint(keys=('model',))
            if workspace.global_step >= total_steps:
                break
            if cfg.training.max_train_steps is not None and batch_idx >= cfg.training.max_train_steps - 1:
                break

        workspace.epoch += 1
        val_loss = validation_loss(model, val_dataloader, cfg.training.val_max_batches, local_rank)
        if is_main:
            wandb_run.log({'epoch_train_loss': float(np.mean(train_losses)), 'val_loss': val_loss},
                          step=workspace.global_step)
            cprint(f"Epoch {epoch} | step {workspace.global_step} | val loss {val_loss:.5f}", 'green')
            workspace.save_checkpoint(keys=('model',))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()

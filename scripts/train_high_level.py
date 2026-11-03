"""Train the high-level policy on the low level's first task.dataset.n_demo demos, of which
dataset.val_ratio (at least one) is held out for validation; see README "Training".
"""
import copy
import os
import pathlib

import hydra
import numpy as np
import torch
import tqdm
import wandb
from omegaconf import OmegaConf
from hydra.core.hydra_config import HydraConfig
from torch.utils.data import DataLoader

from g2d_policy.policy.high_level import build_high_level_model, make_high_level_input, gmm_loss

OmegaConf.register_new_resolver("eval", eval, replace=True)


def prepare_batch(batch, device):
    obs = {k: v[:, -1].to(device) for k, v in batch['obs'].items()}
    model_input = make_high_level_input(obs['point_cloud'], obs['imagin_robot'])
    target = obs['goal_gripper_pcd'][..., :3]
    return model_input, target


def val_loss(model, loader, cfg, device):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            model_input, target = prepare_batch(batch, device)
            loss = gmm_loss(model_input, model(model_input), target, cfg.fixed_variance, cfg.uniform_weights_coeff)
            losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def recalibrate_bn(model, loader, n_batches, device):
    """Copy of the model with BatchNorm statistics re-estimated on n_batches training batches. The
    running statistics (momentum 0.1) only follow the last few batches and can be far enough off
    to break the eval-mode model.
    """
    if n_batches <= 0:
        return model
    model = copy.deepcopy(model)
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None                       # cumulative average instead of a moving one
    model.train()
    for i, batch in enumerate(loader):
        if i == n_batches:
            break
        model(prepare_batch(batch, device)[0])
    return model.eval()


@hydra.main(version_base=None,
            config_path=str(pathlib.Path(__file__).parent.parent.joinpath('g2d_policy', 'config')),
            config_name='high_level')
def main(cfg):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)
    output_dir = HydraConfig.get().runtime.output_dir

    dataset = hydra.utils.instantiate(cfg.dataset)
    train_loader = DataLoader(dataset, **cfg.dataloader)
    val_loader = DataLoader(dataset.get_validation_dataset(), **cfg.val_dataloader)

    model = build_high_level_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    wandb.init(dir=output_dir, config=OmegaConf.to_container(cfg, resolve=True), **cfg.logging)

    for epoch in range(cfg.num_epochs):
        model.train()
        train_losses = []
        for batch in tqdm.tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            model_input, target = prepare_batch(batch, device)
            loss = gmm_loss(model_input, model(model_input), target, cfg.fixed_variance, cfg.uniform_weights_coeff)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        log = {'epoch': epoch + 1, 'train_loss': float(np.mean(train_losses)),
               'val_loss': val_loss(model, val_loader, cfg, device)}
        last = epoch + 1 == cfg.num_epochs
        if (epoch + 1) % cfg.save_every == 0 or last:
            # checkpoints are saved with re-estimated BatchNorm statistics; training continues unchanged
            saved = recalibrate_bn(model, train_loader, cfg.bn_recalib_batches, device)
            log['val_loss_saved'] = val_loss(saved, val_loader, cfg, device)
            if (epoch + 1) % cfg.save_every == 0:
                torch.save(saved.state_dict(), os.path.join(output_dir, f"high_level_epoch_{epoch + 1}.pt"))
            if last:
                torch.save(saved.state_dict(), os.path.join(output_dir, "high_level.pt"))
        print(log)
        wandb.log(log)


if __name__ == "__main__":
    main()

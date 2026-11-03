"""Low-level training / evaluation workspace. Checkpoints are dicts
{'cfg', 'state_dicts': {'model'[, 'ema_model', 'optimizer']}, 'pickles': {'global_step', 'epoch'}}.
"""
import copy
import os
import pathlib
import random

import dill
import hydra
import numpy as np
import torch
import tqdm
import wandb
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf
from termcolor import cprint
from torch.utils.data import DataLoader

from g2d_policy.common.pytorch_util import dict_apply, optimizer_to
from g2d_policy.model.common.lr_scheduler import get_scheduler
from g2d_policy.policy.dp3 import DP3


OmegaConf.register_new_resolver("eval", eval, replace=True)


class LowLevelWorkspace:
    include_keys = ('global_step', 'epoch')

    def __init__(self, cfg: OmegaConf, output_dir=None):
        self.cfg = cfg
        self._output_dir = output_dir

        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        self.model: DP3 = hydra.utils.instantiate(cfg.policy)
        self.ema_model: DP3 = copy.deepcopy(self.model) if cfg.training.use_ema else None
        self.optimizer = hydra.utils.instantiate(cfg.optimizer, params=self.model.parameters())
        self.global_step = 0
        self.epoch = 0

    @property
    def output_dir(self):
        if self._output_dir is None:
            return HydraConfig.get().runtime.output_dir
        return self._output_dir

    def save_checkpoint(self, path=None, tag='latest', keys=('model', 'ema_model', 'optimizer')):
        path = pathlib.Path(path) if path is not None else \
            pathlib.Path(self.output_dir).joinpath('checkpoints', f'{tag}.ckpt')
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {'cfg': self.cfg, 'state_dicts': dict(), 'pickles': dict()}
        for key in keys:
            value = getattr(self, key)
            if value is not None:
                payload['state_dicts'][key] = _unwrap(value).state_dict()
        for key in self.include_keys:
            payload['pickles'][key] = dill.dumps(getattr(self, key))
        torch.save(payload, path.open('wb'), pickle_module=dill)
        return str(path.absolute())

    def load_checkpoint(self, path):
        payload = torch.load(pathlib.Path(path).open('rb'), pickle_module=dill, map_location='cpu')
        for key, value in payload['state_dicts'].items():
            if getattr(self, key, None) is not None:
                getattr(self, key).load_state_dict(value)
        for key in self.include_keys:
            if key in payload['pickles']:
                setattr(self, key, dill.loads(payload['pickles'][key]))
        return payload

    def load_pretrained(self, path):
        """Initialize the network from a G2D-Pretrain checkpoint (weights only)."""
        _require_file(path, 'G2D-Pretrain checkpoint (training.pretrained_ckpt)',
                      'it is written by scripts/pretrain_low_level.py, see README "Pretraining"')
        payload = torch.load(pathlib.Path(path).open('rb'), pickle_module=dill, map_location='cpu')
        self.model.load_state_dict(payload['state_dicts']['model'])
        if self.ema_model is not None:
            self.ema_model = copy.deepcopy(self.model)
        cprint(f"Loaded pretrained weights from {path}", 'magenta')

    def train(self):
        cfg = copy.deepcopy(self.cfg)

        # the adaptor only exists to fine-tune the Shadow-hand pretrained network; never train it from scratch
        if cfg.policy.use_manual_adaptor and cfg.training.pretrained_ckpt is None:
            raise ValueError('method=g2d_policy fine-tunes a G2D-Pretrain checkpoint: set training.pretrained_ckpt=<path> '
                             '(README "Pretraining"), or use method=hp_scratch to train without pretraining.')
        if cfg.training.pretrained_ckpt is not None:
            self.load_pretrained(cfg.training.pretrained_ckpt)

        dataset = hydra.utils.instantiate(cfg.task.dataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        normalizer = dataset.get_normalizer()
        self.model.set_normalizer(normalizer)
        if self.ema_model is not None:
            self.ema_model.set_normalizer(normalizer)

        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=len(train_dataloader) * cfg.training.num_epochs,
            last_epoch=self.global_step - 1
        )
        ema = hydra.utils.instantiate(cfg.ema, model=self.ema_model) if cfg.training.use_ema else None

        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )

        device = torch.device(cfg.training.device)
        self.model.to(device)
        if self.ema_model is not None:
            self.ema_model.to(device)
        optimizer_to(self.optimizer, device)

        for local_epoch_idx in range(cfg.training.num_epochs):
            train_losses = list()
            with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}",
                           leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                for batch_idx, batch in enumerate(tepoch):
                    batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                    loss, loss_dict = self.model.compute_loss(batch)
                    loss.backward()
                    self.optimizer.step()
                    self.optimizer.zero_grad()
                    lr_scheduler.step()
                    if ema is not None:
                        ema.step(self.model)

                    train_losses.append(loss.item())
                    tepoch.set_postfix(loss=loss.item(), refresh=False)
                    wandb_run.log({'train_loss': loss.item(), 'lr': lr_scheduler.get_last_lr()[0],
                                   'epoch': self.epoch, 'global_step': self.global_step},
                                  step=self.global_step)
                    self.global_step += 1
                    if cfg.training.max_train_steps is not None and batch_idx >= cfg.training.max_train_steps - 1:
                        break

            epoch_train_loss = float(np.mean(train_losses))
            wandb_run.log({'epoch_train_loss': epoch_train_loss}, step=self.global_step)
            cprint(f"Epoch {self.epoch} | step {self.global_step} | train loss {epoch_train_loss:.5f}", 'green')
            is_last_epoch = local_epoch_idx == cfg.training.num_epochs - 1
            if self.epoch % cfg.training.checkpoint_every == 0 or is_last_epoch:
                self.save_checkpoint()
            self.epoch += 1

    def eval(self):
        cfg = copy.deepcopy(self.cfg)
        _require_file(cfg.eval.ckpt, 'low-level checkpoint (eval.ckpt)',
                      'scripts/train_low_level.py writes <run dir>/checkpoints/latest.ckpt')
        _require_file(cfg.eval.high_level_ckpt, 'high-level checkpoint (eval.high_level_ckpt)',
                      'scripts/train_high_level.py writes <run dir>/high_level.pt')
        self.load_checkpoint(cfg.eval.ckpt)
        cprint(f"Loaded checkpoint {cfg.eval.ckpt}", 'magenta')

        runner = hydra.utils.instantiate(cfg.task.env_runner, output_dir=self.output_dir,
                                         high_level_ckpt=cfg.eval.high_level_ckpt)
        policy = self.ema_model if cfg.eval.use_ema else self.model
        policy.eval()
        policy.cuda()

        runner_log = runner.run(policy)
        for key, value in runner_log.items():
            cprint(f"{key}: {value:.4f}", 'magenta')
        with open(os.path.join(self.output_dir, 'eval_results.txt'), 'w') as f:
            for key, value in runner_log.items():
                f.write(f"{key}: {value}\n")
        return runner_log


def _unwrap(module):
    return module.module if isinstance(module, torch.nn.parallel.DistributedDataParallel) else module


def _require_file(path, what, hint):
    if not os.path.isfile(path):
        raise FileNotFoundError(f'{what} not found: {path} ({hint}). Relative paths are resolved '
                                f'from the current directory {os.getcwd()}.')

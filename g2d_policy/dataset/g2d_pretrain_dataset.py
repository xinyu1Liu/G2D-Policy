"""G2D-Pretrain trajectories from DexCraft's ``scripts/dexonomy/collect_dataset.py`` (floating Shadow hand).

Layout: ``<dataset_path>/[<grasp_type>/]demo_<i>/{actions,state,pointcloud,hand_pcd,goal_gripper_pcd}.npy``.
Full trajectories are used; n_val_per_group trajectories of each group, drawn with `seed`, are held out for
validation.
"""
from typing import Dict, List
import copy
import re
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from g2d_policy.dataset.base_dataset import BaseDataset
from g2d_policy.common.pytorch_util import dict_apply
from g2d_policy.model.common.normalizer import LinearNormalizer


KEY_TRANSFER = {
    'point_cloud': 'pointcloud',
    'goal_gripper_pcd': 'goal_gripper_pcd',
    'agent_pos': 'state',
    'imagin_robot': 'hand_pcd',
}


def _natural_key(path):
    # numbers compare as numbers: demo_2 < demo_10, 2_Small_Diameter < 10_Power_Disk
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', path.name)]


def _list_demo_groups(dataset_path) -> List[List[Path]]:
    root = Path(dataset_path)
    if not root.is_dir():
        raise FileNotFoundError(
            f'{dataset_path} not found. Generate G2D-Pretrain trajectories there first (README, "Pretraining").')
    if any(p.name.startswith('demo_') for p in root.iterdir() if p.is_dir()):
        group_dirs = [root]
    else:
        group_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=_natural_key)
    return [sorted((p for p in g.iterdir() if p.is_dir() and p.name.startswith('demo_')), key=_natural_key)
            for g in group_dirs]


class G2DPretrainDataset(BaseDataset):
    def __init__(self,
            dataset_path: str,
            shape_meta: dict,
            horizon=1,
            n_obs_steps=None,
            n_val_per_group=10,
            seed=42,
        ):
        self.dataset_path = dataset_path
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.obs_keys = list(shape_meta['obs'].keys())

        # random rather than the first demos: consecutive demos come from the same objects
        rng = np.random.default_rng(seed)
        self.train_groups, val_dirs = [], []
        for demos in _list_demo_groups(dataset_path):
            is_val = np.zeros(len(demos), dtype=bool)
            is_val[rng.choice(len(demos), size=min(n_val_per_group, len(demos)), replace=False)] = True
            val_dirs += [d for d, v in zip(demos, is_val) if v]
            self.train_groups.append([d for d, v in zip(demos, is_val) if not v])
        train_dirs = [d for demos in self.train_groups for d in demos]
        print(f"Found {len(train_dirs)} training and {len(val_dirs)} validation trajectories.")
        if not train_dirs or not val_dirs:
            raise ValueError(
                f'{dataset_path}: need both training and validation trajectories '
                f'(n_val_per_group={n_val_per_group} demo_<i> of every group are held out for validation).')
        self._set_demos(train_dirs)
        self._val_dirs = val_dirs

    def _set_demos(self, demo_dirs):
        lengths = []
        for d in tqdm(demo_dirs, desc="Indexing trajectories", mininterval=5.0):
            lengths.append(np.load(d / 'actions.npy', mmap_mode='r').shape[0])
        n_windows = np.maximum(np.asarray(lengths, dtype=np.int64) - self.horizon + 1, 0)
        if n_windows.sum() == 0:
            raise ValueError(f'None of the {len(demo_dirs)} trajectories has {self.horizon} steps (horizon).')
        self.demo_dirs = demo_dirs
        self.cum_windows = np.cumsum(n_windows)

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set._set_demos(self._val_dirs)
        return val_set

    def get_normalizer(self, trajs_per_group=10, seed=42) -> LinearNormalizer:
        """'limits' normalizer fit on trajs_per_group training trajectories drawn from every group (fixed seed)."""
        rng = np.random.default_rng(seed)
        files = [('action', 'actions')] + [(key, KEY_TRANSFER[key]) for key in self.obs_keys]
        extremes = {key: [] for key, _ in files}
        for demos in tqdm(self.train_groups, desc="Fitting normalizer", mininterval=5.0):
            if not demos:
                continue
            for i in rng.choice(len(demos), size=min(trajs_per_group, len(demos)), replace=False):
                for key, name in files:
                    value = np.load(demos[i] / f'{name}.npy', mmap_mode='r')
                    value = value.reshape(-1, value.shape[-1])
                    extremes[key].append(np.stack([value.min(axis=0), value.max(axis=0)]))
        # 'limits' only uses the per-dim min / max, so the per-trajectory extremes give the same scale and offset
        # as all frames (the stored mean / std are those of the extremes)
        normalizer = LinearNormalizer()
        normalizer.fit({key: np.concatenate(v) for key, v in extremes.items()}, last_n_dims=1, mode='limits')
        return normalizer

    def __len__(self):
        return int(self.cum_windows[-1]) if len(self.cum_windows) > 0 else 0

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        demo_idx = int(np.searchsorted(self.cum_windows, idx, side='right'))
        start = idx - (int(self.cum_windows[demo_idx - 1]) if demo_idx > 0 else 0)
        demo_dir = self.demo_dirs[demo_idx]
        end = start + self.horizon
        T_slice = slice(self.n_obs_steps)

        obs = dict()
        for key in self.obs_keys:
            arr = np.load(demo_dir / f"{KEY_TRANSFER[key]}.npy", mmap_mode='r')
            obs[key] = np.array(arr[start:end][T_slice], dtype=np.float32)
        actions = np.load(demo_dir / "actions.npy", mmap_mode='r')
        return {
            'obs': dict_apply(obs, torch.from_numpy),
            'action': torch.from_numpy(np.array(actions[start:end], dtype=np.float32)),
        }

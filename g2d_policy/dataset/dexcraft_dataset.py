"""DexCraft demos: robomimic-style HDF5 rendered by DexCraft's ``scripts/mimicgen/dataset_states_to_obs.py``.

The first ``n_demo`` demos are cached as ``<dataset_path>.<n_demo>.zarr.zip``. The cache is not checked
against the HDF5: delete it after re-rendering.
"""
from typing import Dict
import os
import copy
import concurrent.futures
import multiprocessing

import h5py
import numpy as np
import torch
import zarr
from filelock import FileLock
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from g2d_policy.dataset.base_dataset import BaseDataset
from g2d_policy.common.pytorch_util import dict_apply
from g2d_policy.model.common.normalizer import LinearNormalizer
from g2d_policy.common.replay_buffer import ReplayBuffer
from g2d_policy.common.sampler import SequenceSampler, get_val_mask


KEY_TRANSFER = {
    'point_cloud': 'pointcloud',
    'goal_gripper_pcd': 'goal_gripper_pcd',
    'agent_pos': 'state',
    'imagin_robot': 'hand_pcd',
}


class DexCraftDataset(BaseDataset):
    def __init__(self,
            dataset_path: str,
            shape_meta: dict,
            n_demo: int,
            horizon=1,
            pad_before=0,
            pad_after=0,
            n_obs_steps=None,
            use_cache=True,
            seed=42,
            val_ratio=0.0,
        ):
        cache_zarr_path = f'{dataset_path}.{n_demo}.zarr.zip'
        if not os.path.isfile(dataset_path) and not (use_cache and os.path.exists(cache_zarr_path)):
            raise FileNotFoundError(
                f'{dataset_path} not found. Render the DexCraft demos to this path first (README, "Data").')
        if use_cache:
            with FileLock(cache_zarr_path + '.lock'):
                if not os.path.exists(cache_zarr_path):
                    print(f'Creating replay buffer cache {cache_zarr_path}')
                    replay_buffer = _convert_hdf5_to_replay(
                        store=zarr.MemoryStore(), shape_meta=shape_meta,
                        dataset_path=dataset_path, n_demo=n_demo)
                    try:
                        with zarr.ZipStore(cache_zarr_path) as zip_store:
                            replay_buffer.save_to_store(store=zip_store)
                    except Exception as e:
                        if os.path.exists(cache_zarr_path):
                            os.remove(cache_zarr_path)
                        raise e
                else:
                    print(f'Loading replay buffer cache {cache_zarr_path}')
                    with zarr.ZipStore(cache_zarr_path, mode='r') as zip_store:
                        replay_buffer = ReplayBuffer.copy_from_store(
                            src_store=zip_store, store=zarr.MemoryStore())
        else:
            replay_buffer = _convert_hdf5_to_replay(
                store=zarr.MemoryStore(), shape_meta=shape_meta,
                dataset_path=dataset_path, n_demo=n_demo)

        pc_keys, lowdim_keys = _split_keys(shape_meta)
        key_first_k = dict()
        if n_obs_steps is not None:
            for key in pc_keys + lowdim_keys:
                key_first_k[key] = n_obs_steps

        val_mask = get_val_mask(
            n_episodes=replay_buffer.n_episodes,
            val_ratio=val_ratio,
            seed=seed)
        train_mask = ~val_mask
        self.sampler = SequenceSampler(
            replay_buffer=replay_buffer,
            sequence_length=horizon,
            pad_before=pad_before,
            pad_after=pad_after,
            episode_mask=train_mask,
            key_first_k=key_first_k)

        self.replay_buffer = replay_buffer
        self.pc_keys = pc_keys
        self.lowdim_keys = lowdim_keys
        self.n_obs_steps = n_obs_steps
        self.train_mask = train_mask
        self.horizon = horizon
        self.pad_before = pad_before
        self.pad_after = pad_after

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.sampler = SequenceSampler(
            replay_buffer=self.replay_buffer,
            sequence_length=self.horizon,
            pad_before=self.pad_before,
            pad_after=self.pad_after,
            episode_mask=~self.train_mask
            )
        val_set.train_mask = ~self.train_mask
        return val_set

    def get_normalizer(self, mode='limits', **kwargs) -> LinearNormalizer:
        data = {key: self.replay_buffer[key] for key in ['action'] + self.lowdim_keys + self.pc_keys}
        normalizer = LinearNormalizer()
        normalizer.fit(data=data, last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def __len__(self):
        return len(self.sampler)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        threadpool_limits(1)
        data = self.sampler.sample_sequence(idx)
        T_slice = slice(self.n_obs_steps)
        obs_dict = {key: data[key][T_slice].astype(np.float32) for key in self.pc_keys + self.lowdim_keys}
        return {
            'obs': dict_apply(obs_dict, torch.from_numpy),
            'action': torch.from_numpy(data['action'].astype(np.float32))
        }


def _split_keys(shape_meta):
    pc_keys, lowdim_keys = list(), list()
    for key, attr in shape_meta['obs'].items():
        if attr.get('type', 'low_dim') == 'point_cloud':
            pc_keys.append(key)
        else:
            lowdim_keys.append(key)
    return pc_keys, lowdim_keys


def _convert_hdf5_to_replay(store, shape_meta, dataset_path, n_demo, n_workers=None):
    if n_workers is None:
        n_workers = multiprocessing.cpu_count()
    max_inflight_tasks = n_workers * 5
    pc_keys, lowdim_keys = _split_keys(shape_meta)

    root = zarr.group(store)
    data_group = root.require_group('data', overwrite=True)
    meta_group = root.require_group('meta', overwrite=True)

    with h5py.File(dataset_path) as file:
        demos = file['data']
        if n_demo > len(demos):
            raise ValueError(f'Requested {n_demo} demos but {dataset_path} only has {len(demos)}')
        episode_ends = list()
        prev_end = 0
        for i in range(n_demo):
            prev_end += demos[f'demo_{i}']['actions'].shape[0]
            episode_ends.append(prev_end)
        n_steps = episode_ends[-1]
        episode_starts = [0] + episode_ends[:-1]
        meta_group.array('episode_ends', episode_ends, dtype=np.int64, compressor=None, overwrite=True)

        for key in tqdm(lowdim_keys + ['action'], desc="Loading lowdim data"):
            data_key = 'actions' if key == 'action' else 'obs/' + KEY_TRANSFER[key]
            this_data = np.concatenate(
                [demos[f'demo_{i}'][data_key][:].astype(np.float32) for i in range(n_demo)], axis=0)
            expected = shape_meta['action']['shape'] if key == 'action' else shape_meta['obs'][key]['shape']
            assert this_data.shape == (n_steps,) + tuple(expected), \
                f'{key}: expected {(n_steps,) + tuple(expected)}, got {this_data.shape}'
            data_group.array(name=key, data=this_data, shape=this_data.shape,
                             chunks=this_data.shape, compressor=None, dtype=this_data.dtype)

        # point clouds, copied frame by frame in a thread pool; f.result() re-raises a failed copy's exception
        def pc_copy(zarr_arr, zarr_idx, hdf5_arr, hdf5_idx):
            zarr_arr[zarr_idx] = hdf5_arr[hdf5_idx]

        with tqdm(total=n_steps * len(pc_keys), desc="Loading point cloud data", mininterval=1.0) as pbar:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
                futures = set()
                for key in pc_keys:
                    n, c = tuple(shape_meta['obs'][key]['shape'])
                    zarr_arr = data_group.require_dataset(
                        name=key, shape=(n_steps, n, c), chunks=(1, n, c), dtype=np.float32)
                    for episode_idx in range(n_demo):
                        hdf5_arr = demos[f'demo_{episode_idx}']['obs'][KEY_TRANSFER[key]]
                        for hdf5_idx in range(hdf5_arr.shape[0]):
                            if len(futures) >= max_inflight_tasks:
                                completed, futures = concurrent.futures.wait(
                                    futures, return_when=concurrent.futures.FIRST_COMPLETED)
                                for f in completed:
                                    f.result()
                                pbar.update(len(completed))
                            futures.add(executor.submit(
                                pc_copy, zarr_arr, episode_starts[episode_idx] + hdf5_idx, hdf5_arr, hdf5_idx))
                completed, futures = concurrent.futures.wait(futures)
                for f in completed:
                    f.result()
                pbar.update(len(completed))

    return ReplayBuffer(root)

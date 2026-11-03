"""Thin wrapper around the DexCraft ManiSkill3 tasks (xArm6 + LEAP hand)."""
import gymnasium as gym
import numpy as np
from mani_skill.utils.wrappers import RecordEpisode

import dexcraft.envs  # noqa: F401  (registers SprayBottle-v1, Lighter-v1, ...)


class DexCraftEnv:
    """Returns observations as dicts of torch tensors with a leading num_envs=1 dim:
    point_cloud (1, 1024, 6), imagin_robot (1, 16, 3), agent_pos (1, 74)."""

    def __init__(self, task_name, video_dir=None):
        env = gym.make(
            task_name,
            robot_uids="xarm6_leap",
            obs_mode="pointcloud",
            reward_mode=None,
            control_mode="pd_ee_target_delta_pose",
            render_mode="rgb_array",
            sensor_configs=dict(shader_pack="default"),
            human_render_camera_configs=dict(shader_pack="default"),
            viewer_camera_configs=dict(shader_pack="default"),
            num_envs=1,
            sim_backend="auto",
            enable_shadow=True,
            parallel_in_single_scene=False,
        )
        if video_dir is not None:
            env = RecordEpisode(env, video_dir, trajectory_name="episode",
                                save_video=True, info_on_video=False, save_trajectory=False)
        self.env = env
        self._seed = None

    @staticmethod
    def _convert_obs(obs):
        obs_dict = {
            'agent_pos': obs['state'],
            'point_cloud': obs['pointcloud'],
            'imagin_robot': obs['hand_pcd'],
        }
        if obs_dict['point_cloud'].ndim == 2:
            obs_dict = {k: v.unsqueeze(0) for k, v in obs_dict.items()}
        return obs_dict

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = int(seed)

    def reset(self):
        obs, _ = self.env.reset(seed=self._seed)
        return self._convert_obs(obs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._convert_obs(obs), reward, terminated | truncated, info

    def close(self):
        self.env.close()

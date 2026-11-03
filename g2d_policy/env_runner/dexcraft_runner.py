"""Closed-loop evaluation: at every policy step the high level predicts the 16 goal hand keypoints, and
the low level predicts an action chunk conditioned on them.
"""
import os
import random

import numpy as np
import torch
import tqdm
from termcolor import cprint

from g2d_policy.env.dexcraft_env import DexCraftEnv
from g2d_policy.env.multistep_wrapper import MultiStepWrapper
from g2d_policy.env_runner.base_runner import BaseRunner
from g2d_policy.policy.base_policy import BasePolicy
from g2d_policy.policy.high_level import build_high_level_model, make_high_level_input, sample_goal


class DexCraftRunner(BaseRunner):
    def __init__(self,
                 output_dir,
                 task_name,
                 high_level_ckpt,
                 n_episodes=500,
                 max_steps=800,
                 n_obs_steps=2,
                 n_action_steps=4,
                 seed=1,
                 save_video=False,
                 ):
        super().__init__(output_dir)
        self.task_name = task_name
        self.n_episodes = n_episodes
        self.seed = seed

        video_dir = os.path.join(output_dir, 'videos') if save_video else None
        self.env = MultiStepWrapper(
            DexCraftEnv(task_name=task_name, video_dir=video_dir),
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps,
            max_episode_steps=max_steps,
        )
        self.max_steps = max_steps

        self.high_level_model = build_high_level_model()
        self.high_level_model.load_state_dict(torch.load(high_level_ckpt, map_location='cpu'))
        self.high_level_model.eval()

    @torch.no_grad()
    def predict_goal(self, obs):
        """obs: point_cloud (To, N, C), imagin_robot (To, 16, 3) -> goal (1, 16, 3)"""
        model_input = make_high_level_input(obs['point_cloud'][-1:], obs['imagin_robot'][-1:]).float()
        pred = self.high_level_model(model_input)
        return sample_goal(model_input, pred)

    def run(self, policy: BasePolicy):
        device = policy.device
        self.high_level_model.to(device)

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        # distinct episode seeds from their own generator: the environment also draws from the global numpy RNG
        # (point-cloud padding), which would otherwise make the episode set depend on the policy
        episode_seeds = np.random.default_rng(self.seed).choice(25536, size=self.n_episodes, replace=False)

        successes = []
        for episode_id in tqdm.tqdm(range(self.n_episodes), desc=f"DexCraft {self.task_name}", leave=False):
            self.env.seed(int(episode_seeds[episode_id]))
            obs = self.env.reset()
            policy.reset()

            success = np.array([False])
            for _ in range(self.max_steps):
                obs_dict = {k: v.to(device).transpose(0, 1) for k, v in obs.items()}
                goal = self.predict_goal({k: v[0] for k, v in obs_dict.items()})
                obs_dict['goal_gripper_pcd'] = goal.unsqueeze(1).expand(-1, obs_dict['imagin_robot'].shape[1], -1, -1)

                with torch.no_grad():
                    action = policy.predict_action(obs_dict)['action']
                obs, reward, done, info = self.env.step(action.transpose(0, 1).cpu().numpy())

                success = np.logical_or(success, torch.max(info['success'], dim=0)[0].cpu().numpy())
                if np.all(done.cpu().numpy()):
                    break

            successes.append(success)
            cprint(f"Episode {episode_id} | success rate so far: {np.mean(successes):.3f} "
                   f"({int(np.sum(successes))}/{episode_id + 1})", 'cyan', flush=True)

        sr = float(np.mean(successes))
        cprint(f"{self.task_name} success rate over {self.n_episodes} episodes: {sr:.3f}", 'green')
        self.env.close()
        return {'success_rate': sr, 'test_mean_score': sr}

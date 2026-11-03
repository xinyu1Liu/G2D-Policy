"""Stacks the last n_obs_steps observations and executes n_action_steps actions per call."""
from collections import defaultdict, deque

import torch


def stack_last_n_obs(all_obs, n_steps):
    all_obs = list(all_obs)
    result = torch.zeros((n_steps,) + all_obs[-1].shape, dtype=all_obs[-1].dtype, device=all_obs[-1].device)
    start_idx = -min(n_steps, len(all_obs))
    result[start_idx:] = torch.stack(all_obs[start_idx:])
    if n_steps > len(all_obs):
        result[:start_idx] = result[start_idx]
    return result


class MultiStepWrapper:
    def __init__(self, env, n_obs_steps, n_action_steps, max_episode_steps=None):
        self.env = env
        self.n_obs_steps = n_obs_steps
        self.n_action_steps = n_action_steps
        self.max_episode_steps = max_episode_steps
        self._clear(None)

    def _clear(self, obs):
        self.obs = deque([obs] if obs is not None else [], maxlen=self.n_obs_steps + 1)
        self.reward = list()
        self.done = list()
        self.info = defaultdict(lambda: deque(maxlen=self.n_action_steps))

    def seed(self, seed=None):
        self.env.seed(seed)

    def reset(self):
        self._clear(self.env.reset())
        return self._get_obs()

    def step(self, action):
        """action: (n_action_steps, num_envs, action_dim)"""
        for act in action:
            if len(self.done) > 0 and torch.stack(self.done)[:, -1].all():
                break
            observation, reward, done, info = self.env.step(act)
            self.obs.append(observation)
            self.reward.append(reward)
            if self.max_episode_steps is not None and len(self.reward) >= self.max_episode_steps:
                done[:] = True
            self.done.append(done)
            for key, value in info.items():
                self.info[key].append(value)

        reward = torch.sum(torch.stack(self.reward), dim=0)
        done = torch.max(torch.stack(self.done), dim=0)[0]
        info = {k: torch.stack(list(v)) if isinstance(v[0], torch.Tensor) else list(v)
                for k, v in self.info.items()}
        return self._get_obs(), reward, done, info

    def _get_obs(self):
        return {key: stack_last_n_obs([obs[key] for obs in self.obs], self.n_obs_steps)
                for key in self.obs[-1].keys()}

    def close(self):
        self.env.close()

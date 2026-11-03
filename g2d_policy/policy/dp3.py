"""Goal-conditioned low-level policy: DP3 conditioned on the scene point cloud, the current and goal hand
keypoints (16 each, Act3D-style encoder) and the proprioceptive state.

With ``use_manual_adaptor=True`` the network keeps the Shadow-hand layout of G2D-Pretrain (state 91-D,
action 28-D), and the xArm6 + LEAP data of DexCraft (state 74-D, action 22-D) is mapped into it with
fixed index maps.
"""
from typing import Dict

import torch
import torch.nn.functional as F
from einops import reduce
from termcolor import cprint

from g2d_policy.model.common.normalizer import LinearNormalizer
from g2d_policy.policy.base_policy import BasePolicy
from g2d_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from g2d_policy.model.diffusion.ddim_scheduler import DDIMScheduler
from g2d_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from g2d_policy.common.pytorch_util import dict_apply
from g2d_policy.model.vision.act3d_encoder import DP3Encoder


SHADOW_STATE_DIM = 91
SHADOW_ACTION_DIM = 28
# LEAP joints are in DexCraft's hand-controller order (leap_1, leap_5, leap_9, leap_12, leap_0, ...).
# Shadow joint i <- LEAP joint LEAP_TO_SHADOW_JOINT[i] (-1: no counterpart, zero-filled)
LEAP_TO_SHADOW_JOINT = [4, 0, 8, 12, 5, 1, 9, 13, 6, 2, 10, 14, -1, -1, -1, -1, -1, 7, 3, -1, 11, 15]
# LEAP joint i <- Shadow joint SHADOW_TO_LEAP_JOINT[i]
SHADOW_TO_LEAP_JOINT = [1, 5, 9, 18, 0, 4, 8, 17, 2, 6, 10, 20, 3, 7, 11, 21]
# Shadow hand joints in hand-controller order (action slots, controller targets) and in URDF order (qpos, qvel)
SHADOW_HAND_JOINTS = ['FFJ4', 'FFJ3', 'FFJ2', 'FFJ1', 'MFJ4', 'MFJ3', 'MFJ2', 'MFJ1', 'RFJ4', 'RFJ3', 'RFJ2', 'RFJ1',
                      'LFJ5', 'LFJ4', 'LFJ3', 'LFJ2', 'LFJ1', 'THJ5', 'THJ4', 'THJ3', 'THJ2', 'THJ1']
SHADOW_HAND_JOINTS_URDF = ['FFJ4', 'MFJ4', 'RFJ4', 'LFJ5', 'THJ5', 'FFJ3', 'MFJ3', 'RFJ3', 'LFJ4', 'THJ4', 'FFJ2',
                           'MFJ2', 'RFJ2', 'LFJ3', 'THJ3', 'FFJ1', 'MFJ1', 'RFJ1', 'LFJ2', 'THJ2', 'LFJ1', 'THJ1']

# State layouts (DexCraft obs['state']):
#   LEAP 74-D:   [0:6] xArm qpos, [6:22] hand qpos (controller order), [22:44] qvel,
#                [44:51] arm target pose (xyz, wxyz), [51:67] hand targets, [67:74] tcp pose
#   Shadow 91-D: [0:6] base qpos (x, y, z, rz, ry, rx), [6:28] hand qpos (URDF order), [28:56] qvel,
#                [56:62] base targets (x, y, z, rx, ry, rz), [62:84] hand targets (controller order), [84:91] tcp pose
# Hand joint entries go to their corresponding Shadow joints (others zero); arm/base blocks and tcp pose are copied
# by position. Limitation: xArm joint angles do not correspond to the base x/y/z/rotations, and leap[50] (qz of the
# arm target pose) is dropped.


def _leap_to_shadow_state_indices():
    pairs = [(i, i) for i in range(6)]                  # arm joint qpos -> floating-base qpos
    pairs += [(28 + i, 22 + i) for i in range(6)]       # arm joint qvel -> floating-base qvel
    pairs += [(56 + i, 44 + i) for i in range(6)]       # arm target pose (xyz, qw, qx, qy) -> base targets
    pairs += [(84 + i, 67 + i) for i in range(7)]       # tcp pose
    for leap_joint, slot in enumerate(SHADOW_TO_LEAP_JOINT):
        urdf_idx = SHADOW_HAND_JOINTS_URDF.index(SHADOW_HAND_JOINTS[slot])
        pairs += [(6 + urdf_idx, 6 + leap_joint),       # qpos
                  (34 + urdf_idx, 28 + leap_joint),     # qvel
                  (62 + slot, 51 + leap_joint)]         # hand controller target
    shadow_idx, leap_idx = zip(*pairs)
    return list(shadow_idx), list(leap_idx)


SHADOW_STATE_IDX, LEAP_STATE_IDX = _leap_to_shadow_state_indices()


def leap_state_to_shadow(state):
    out = torch.zeros(*state.shape[:-1], SHADOW_STATE_DIM, device=state.device, dtype=state.dtype)
    out[..., SHADOW_STATE_IDX] = state[..., LEAP_STATE_IDX]
    return out


def leap_action_to_shadow(action):
    out = torch.zeros(*action.shape[:-1], SHADOW_ACTION_DIM, device=action.device, dtype=action.dtype)
    out[..., :6] = action[..., :6]
    for i, j in enumerate(LEAP_TO_SHADOW_JOINT):
        if j != -1:
            out[..., 6 + i] = action[..., 6 + j]
    return out


def shadow_action_to_leap(action):
    out = torch.zeros(*action.shape[:-1], 6 + len(SHADOW_TO_LEAP_JOINT), device=action.device, dtype=action.dtype)
    out[..., :6] = action[..., :6]
    for i, j in enumerate(SHADOW_TO_LEAP_JOINT):
        out[..., 6 + i] = action[..., 6 + j]
    return out


class DP3(BasePolicy):
    def __init__(self,
            shape_meta: dict,
            noise_scheduler: DDIMScheduler,
            horizon,
            n_action_steps,
            n_obs_steps,
            num_inference_steps=None,
            diffusion_step_embed_dim=256,
            down_dims=(256, 512, 1024),
            kernel_size=5,
            n_groups=8,
            condition_type="film",
            use_down_condition=True,
            use_mid_condition=True,
            use_up_condition=True,
            use_pc_color=False,
            pointcloud_encoder_cfg=None,
            use_manual_adaptor=False,
            **kwargs):
        super().__init__()
        self.condition_type = condition_type
        self.use_manual_adaptor = use_manual_adaptor
        self.use_pc_color = use_pc_color

        # Keep the pretrained network's Shadow dimensions when adapting LEAP data.
        action_dim = shape_meta['action']['shape'][0]
        obs_dict = dict_apply(shape_meta['obs'], lambda x: x['shape'])
        if use_manual_adaptor:
            action_dim = SHADOW_ACTION_DIM
            obs_dict['agent_pos'] = [SHADOW_STATE_DIM]

        obs_encoder = DP3Encoder(observation_space=obs_dict,
                                 pointcloud_encoder_cfg=pointcloud_encoder_cfg)
        obs_feature_dim = obs_encoder.output_shape()
        global_cond_dim = obs_feature_dim if "cross_attention" in condition_type else obs_feature_dim * n_obs_steps

        model = ConditionalUnet1D(
            input_dim=action_dim,
            local_cond_dim=None,
            global_cond_dim=global_cond_dim,
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims,
            kernel_size=kernel_size,
            n_groups=n_groups,
            condition_type=condition_type,
            use_down_condition=use_down_condition,
            use_mid_condition=use_mid_condition,
            use_up_condition=use_up_condition,
        )

        self.obs_encoder = obs_encoder
        self.model = model
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim,
            obs_dim=0,
            max_n_obs_steps=n_obs_steps,
            fix_obs_steps=True,
            action_visible=False
        )
        self.normalizer = LinearNormalizer()
        self.horizon = horizon
        self.obs_feature_dim = obs_feature_dim
        self.action_dim = action_dim
        self.n_action_steps = n_action_steps
        self.n_obs_steps = n_obs_steps
        self.kwargs = kwargs

        if num_inference_steps is None:
            num_inference_steps = noise_scheduler.config.num_train_timesteps
        self.num_inference_steps = num_inference_steps
        cprint(f"[DP3] action dim: {action_dim}, use_manual_adaptor: {use_manual_adaptor}", "yellow")

    def _normalize_obs(self, obs):
        nobs = self.normalizer.normalize(obs)
        if self.use_manual_adaptor:
            nobs['agent_pos'] = leap_state_to_shadow(nobs['agent_pos'])
        if not self.use_pc_color:
            nobs['point_cloud'] = nobs['point_cloud'][..., :3]
        return nobs

    def _encode_obs(self, nobs, batch_size):
        this_nobs = dict_apply(nobs, lambda x: x[:, :self.n_obs_steps, ...].reshape(-1, *x.shape[2:]))
        nobs_features = self.obs_encoder(this_nobs)
        if "cross_attention" in self.condition_type:
            return nobs_features.reshape(batch_size, self.n_obs_steps, -1)
        return nobs_features.reshape(batch_size, -1)

    def conditional_sample(self,
            condition_data, condition_mask,
            local_cond=None, global_cond=None,
            generator=None,
            **kwargs
            ):
        model = self.model
        scheduler = self.noise_scheduler

        trajectory = torch.randn(
            size=condition_data.shape,
            dtype=condition_data.dtype,
            device=condition_data.device)

        scheduler.set_timesteps(self.num_inference_steps)
        for t in scheduler.timesteps:
            trajectory[condition_mask] = condition_data[condition_mask]
            model_output = model(sample=trajectory,
                                 timestep=t,
                                 local_cond=local_cond, global_cond=global_cond)
            trajectory = scheduler.step(model_output, t, trajectory).prev_sample

        trajectory[condition_mask] = condition_data[condition_mask]
        return trajectory

    def predict_action(self, obs_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        obs_dict: point_cloud, imagin_robot, goal_gripper_pcd, agent_pos; each (B, To, ...)
        result: action (B, n_action_steps, Da), action_pred (B, horizon, Da)
        """
        nobs = self._normalize_obs(obs_dict)
        B = next(iter(nobs.values())).shape[0]
        global_cond = self._encode_obs(nobs, B)

        cond_data = torch.zeros(size=(B, self.horizon, self.action_dim), device=self.device, dtype=self.dtype)
        cond_mask = torch.zeros_like(cond_data, dtype=torch.bool)
        nsample = self.conditional_sample(
            cond_data,
            cond_mask,
            global_cond=global_cond,
            **self.kwargs)

        naction_pred = nsample[..., :self.action_dim]
        if self.use_manual_adaptor:
            naction_pred = shadow_action_to_leap(naction_pred)
        action_pred = self.normalizer['action'].unnormalize(naction_pred)

        start = self.n_obs_steps - 1
        end = start + self.n_action_steps
        return {
            'action': action_pred[:, start:end],
            'action_pred': action_pred,
        }

    def set_normalizer(self, normalizer: LinearNormalizer):
        self.normalizer.load_state_dict(normalizer.state_dict())

    def compute_loss(self, batch):
        nobs = self._normalize_obs(batch['obs'])
        nactions = self.normalizer['action'].normalize(batch['action'])
        if self.use_manual_adaptor:
            nactions = leap_action_to_shadow(nactions)

        batch_size = nactions.shape[0]
        trajectory = nactions
        cond_data = trajectory
        global_cond = self._encode_obs(nobs, batch_size)

        condition_mask = self.mask_generator(trajectory.shape)

        noise = torch.randn(trajectory.shape, device=trajectory.device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (batch_size,), device=trajectory.device
        ).long()
        noisy_trajectory = self.noise_scheduler.add_noise(trajectory, noise, timesteps)

        loss_mask = ~condition_mask
        noisy_trajectory[condition_mask] = cond_data[condition_mask]

        pred = self.model(sample=noisy_trajectory,
                          timestep=timesteps,
                          local_cond=None,
                          global_cond=global_cond)

        pred_type = self.noise_scheduler.config.prediction_type
        if pred_type == 'epsilon':
            target = noise
        elif pred_type == 'sample':
            target = trajectory
        else:
            raise ValueError(f"Unsupported prediction type {pred_type}")

        loss = F.mse_loss(pred, target, reduction='none')
        loss = loss * loss_mask.type(loss.dtype)
        loss = reduce(loss, 'b ... -> b (...)', 'mean')
        loss = loss.mean()

        return loss, {'bc_loss': loss.item()}

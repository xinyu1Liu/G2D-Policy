"""Goal-conditioned observation encoder of the low-level policy (Act3D-style relative cross-attention).

The attribute names (``gripper_*`` = hand keypoints) are the state-dict keys of existing checkpoints;
renaming them breaks checkpoint loading.
"""
from typing import Dict, List, Type

import copy
import einops
import torch
import torch.nn as nn
from termcolor import cprint

from g2d_policy.model.vision.layers import RelativeCrossAttentionModule, RotaryPositionEncoding3D


NUM_SCENE_POINTS = 1024


def create_mlp(
        input_dim: int,
        output_dim: int,
        net_arch: List[int],
        activation_fn: Type[nn.Module] = nn.ReLU,
) -> List[nn.Module]:
    if len(net_arch) > 0:
        modules = [nn.Linear(input_dim, net_arch[0]), activation_fn()]
    else:
        modules = []
    for idx in range(len(net_arch) - 1):
        modules.append(nn.Linear(net_arch[idx], net_arch[idx + 1]))
        modules.append(activation_fn())
    if output_dim > 0:
        last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
        modules.append(nn.Linear(last_layer_dim, output_dim))
    return modules


class Act3dEncoder(nn.Module):
    """Encodes [scene | hand | goal hand] points into one feature per hand keypoint.

    Input:  (B, NUM_SCENE_POINTS + 2 * num_hand_points, in_channels)
    Output: (B, num_hand_points * 2 * encoder_output_dim)
    """

    def __init__(self,
                 in_channels=6,
                 encoder_output_dim=60,
                 num_hand_points=16,
                 attention_num_heads=3,
                 attention_num_layers=2,
                 ):
        super().__init__()
        self.num_hand_points = num_hand_points

        vision_encoder = nn.Sequential(
            nn.Linear(in_channels, encoder_output_dim),
            nn.ReLU(),
            nn.Linear(encoder_output_dim, encoder_output_dim),
            nn.ReLU(),
            nn.Linear(encoder_output_dim, encoder_output_dim)
        )
        self.nets = nn.ModuleDict({
            'vision_encoder': vision_encoder,
            'relative_pe_layer': RotaryPositionEncoding3D(encoder_output_dim),
            'attn_layers': RelativeCrossAttentionModule(
                encoder_output_dim, attention_num_heads, attention_num_layers),
        })

        # embeds (point, displacement to goal) of each hand keypoint
        position_embedding_mlp = nn.Sequential(
            nn.Linear(in_channels + 3, 128), nn.ReLU(),
            nn.Linear(128, 256), nn.ReLU(),
            nn.Linear(256, encoder_output_dim // 3),
        )
        self.nets['gripper_pcd_position_embedding_mlp'] = position_embedding_mlp
        # one learned embedding shared by all hand keypoints
        self.nets['embed'] = nn.Embedding(1, encoder_output_dim // 3 * 2)

        self.nets['goal_attn_layers'] = RelativeCrossAttentionModule(
            encoder_output_dim, attention_num_heads, attention_num_layers)
        self.nets['goal_pcd_position_embedding_mlp'] = copy.deepcopy(position_embedding_mlp)
        self.nets['goal_embed'] = nn.Embedding(1, encoder_output_dim // 3 * 2)

        self.output_dim = num_hand_points * 2 * encoder_output_dim

    def forward(self, x):
        N_hand = self.num_hand_points
        point_cloud = x[..., :NUM_SCENE_POINTS, :]
        gripper_pcd = x[..., NUM_SCENE_POINTS:NUM_SCENE_POINTS + N_hand, :]
        goal_gripper_pcd = x[..., NUM_SCENE_POINTS + N_hand:NUM_SCENE_POINTS + 2 * N_hand, :]

        B, N, C = point_cloud.shape
        point_cloud_features = self.nets['vision_encoder'](point_cloud.reshape(-1, C)).reshape(B, N, -1)
        point_cloud_features = einops.rearrange(point_cloud_features, "B N D -> N B D")
        point_cloud_rel_pos_embedding = self.nets['relative_pe_layer'](point_cloud)

        displacement_to_goal = goal_gripper_pcd[..., :3] - gripper_pcd[..., :3]
        gripper_pcd_rel_pos_embedding = self.nets['relative_pe_layer'](gripper_pcd)
        gripper_pcd_features = self.nets['embed'].weight.unsqueeze(0).repeat(N_hand, B, 1)
        gripper_pcd_position_embedding = self.nets['gripper_pcd_position_embedding_mlp'](
            torch.cat([gripper_pcd, displacement_to_goal], dim=-1))
        gripper_pcd_position_embedding = einops.rearrange(gripper_pcd_position_embedding, "B N D -> N B D")
        gripper_pcd_features = torch.cat([gripper_pcd_features, gripper_pcd_position_embedding], dim=-1)

        attn_output = self.nets['attn_layers'](
            query=gripper_pcd_features, value=point_cloud_features,
            query_pos=gripper_pcd_rel_pos_embedding, value_pos=point_cloud_rel_pos_embedding,
        )[-1]

        goal_gripper_pcd_rel_pos_embedding = self.nets['relative_pe_layer'](goal_gripper_pcd)
        goal_gripper_pcd_features = self.nets['goal_embed'].weight.unsqueeze(0).repeat(N_hand, B, 1)
        goal_gripper_pcd_position_embedding = self.nets['goal_pcd_position_embedding_mlp'](
            torch.cat([goal_gripper_pcd, displacement_to_goal], dim=-1))
        goal_gripper_pcd_position_embedding = einops.rearrange(goal_gripper_pcd_position_embedding, "B N D -> N B D")
        goal_gripper_pcd_features = torch.cat([goal_gripper_pcd_features, goal_gripper_pcd_position_embedding], dim=-1)

        goal_attn_output = self.nets['goal_attn_layers'](
            query=gripper_pcd_features, value=goal_gripper_pcd_features,
            query_pos=gripper_pcd_rel_pos_embedding, value_pos=goal_gripper_pcd_rel_pos_embedding,
        )[-1]

        obs_feature = torch.cat([attn_output, goal_attn_output], dim=-1)
        obs_feature = einops.rearrange(obs_feature, "N B D -> B N D")
        return obs_feature.flatten(start_dim=1)


class DP3Encoder(nn.Module):
    """Concatenates scene, hand and goal points with one-hot labels, encodes them
    with Act3dEncoder, and appends an MLP embedding of the proprioceptive state."""

    def __init__(self,
                 observation_space: Dict,
                 pointcloud_encoder_cfg,
                 state_mlp_size=(64, 64),
                 state_mlp_activation_fn=nn.ReLU,
                 ):
        super().__init__()
        self.point_cloud_key = 'point_cloud'
        self.imagination_key = 'imagin_robot'
        self.goal_gripper_key = 'goal_gripper_pcd'
        self.state_key = 'agent_pos'

        self.state_shape = observation_space[self.state_key]
        num_hand_points = observation_space[self.imagination_key][0]
        cprint(f"[DP3Encoder] point cloud shape: {observation_space[self.point_cloud_key]}", "yellow")
        cprint(f"[DP3Encoder] hand keypoints: {num_hand_points}, state shape: {self.state_shape}", "yellow")

        self.extractor = Act3dEncoder(num_hand_points=num_hand_points, **pointcloud_encoder_cfg)
        self.num_hand_points = num_hand_points

        net_arch = state_mlp_size[:-1]
        output_dim = state_mlp_size[-1]
        self.state_mlp = nn.Sequential(*create_mlp(self.state_shape[0], output_dim, net_arch, state_mlp_activation_fn))
        self.n_output_channels = self.extractor.output_dim + output_dim
        cprint(f"[DP3Encoder] output dim: {self.n_output_channels}", "red")

    def forward(self, observations: Dict) -> torch.Tensor:
        points = observations[self.point_cloud_key]
        hand_points = observations[self.imagination_key][..., :points.shape[-1]]
        goal_points = observations[self.goal_gripper_key][..., :points.shape[-1]]
        points = torch.cat([points, hand_points, goal_points], dim=1)
        if points.shape[-1] == 3:
            points = torch.cat([points, torch.zeros_like(points)], dim=-1)

        # one-hot labels: scene / hand / goal hand
        N_hand = self.num_hand_points
        points[..., :NUM_SCENE_POINTS, 3:] = torch.tensor([1., 0, 0], device=points.device)
        points[..., NUM_SCENE_POINTS:NUM_SCENE_POINTS + N_hand, 3:] = torch.tensor([0, 1., 0], device=points.device)
        points[..., NUM_SCENE_POINTS + N_hand:, 3:] = torch.tensor([0, 0, 1.], device=points.device)

        pn_feat = self.extractor(points)
        state_feat = self.state_mlp(observations[self.state_key])
        return torch.cat([pn_feat, state_feat], dim=-1)

    def output_shape(self):
        return self.n_output_channels

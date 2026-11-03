"""High-level sub-goal policy: a PointNet++ predicts, for every input point, offsets to the 16 goal hand
keypoints and a mixture logit. Inference samples a point from the mixture weights and returns its mean.
"""
import torch

from g2d_policy.model.vision.pointnet2 import PointNet2_super


NUM_HAND_POINTS = 16


def build_high_level_model():
    return PointNet2_super(num_classes=NUM_HAND_POINTS * 3 + 1, input_channel=6)


def make_high_level_input(point_cloud, hand_pcd):
    """point_cloud: (B, N, >=3), hand_pcd: (B, 16, >=3) -> (B, 6, N + 16)"""
    pcd = point_cloud[..., :3]
    pcd = torch.cat([pcd, torch.zeros_like(pcd)], dim=-1)
    pcd[..., 3] = 1.0
    hand = hand_pcd[..., :3]
    hand = torch.cat([hand, torch.zeros_like(hand)], dim=-1)
    hand[..., 4] = 1.0
    return torch.cat([pcd, hand], dim=1).permute(0, 2, 1)


def sample_goal(model_input, pred):
    """Sample an anchor point from the mixture weights and return its mean goal, (B, 16, 3)."""
    points = model_input.permute(0, 2, 1)[:, :, None, :3]
    batch_size, num_points = points.shape[:2]
    weights = torch.softmax(pred[:, :, -1], dim=1)
    sampled_indices = torch.multinomial(weights, num_samples=1)
    batch_indices = torch.arange(batch_size, device=pred.device).unsqueeze(1)
    means = points + pred[:, :, :-1].reshape(batch_size, num_points, NUM_HAND_POINTS, 3)
    return means[batch_indices, sampled_indices].squeeze(1)


def nll_loss(pred_displacement, gt_displacement, weights, variance, use_weights=True):
    batch_size, pcd_size = pred_displacement.shape[:2]
    if not use_weights:
        weights = torch.ones_like(weights)
    diff = (pred_displacement - gt_displacement).reshape(batch_size, pcd_size, -1)
    log_gaussians = -0.5 * torch.sum((diff ** 2) / variance, dim=2)
    log_mixing_coeffs = torch.clamp(torch.log_softmax(weights, dim=1), min=-10)
    masked_sum = log_gaussians + log_mixing_coeffs
    max_log = torch.max(masked_sum, dim=1, keepdim=True).values
    log_probs = max_log.squeeze(1) + torch.logsumexp(masked_sum - max_log, dim=1)
    return -torch.mean(log_probs)


def gmm_loss(model_input, pred, target, fixed_variance, uniform_weights_coeff):
    """target: ground-truth goal hand keypoints, (B, 16, 3)"""
    points = model_input.permute(0, 2, 1)
    batch_size, num_points = points.shape[:2]
    pred_displacement = pred[:, :, :-1].reshape(batch_size, num_points, NUM_HAND_POINTS, 3)
    gt_displacement = target[:, None, :, :] - points[:, :, None, :3]
    weights = pred[:, :, -1]

    loss = 0
    for var in fixed_variance:
        loss += nll_loss(pred_displacement, gt_displacement, weights, var, use_weights=True)
        loss += uniform_weights_coeff * nll_loss(pred_displacement, gt_displacement, weights, var, use_weights=False)
    return loss

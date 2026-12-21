"""Post-distance pruning for the per-neighbor linear collision penalty."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class NeighborPruning:
    mode: str = 'full'
    protected_distance: float = 0.05
    graph_scale: float = 0.30
    graph_bias: float = 0.5
    motion_weight: float = 0.5
    manipulability_weight: float = 0.5
    closing_weight: float = 1.0

    def __post_init__(self):
        if self.mode not in ('full', 'batched_full', 'distance', 'gnn'):
            raise ValueError('neighbor_pruning.mode must be full, batched_full, distance or gnn')
        if not math.isfinite(self.graph_scale) or self.graph_scale <= 0:
            raise ValueError('graph_scale must be finite and positive')
        for name in ('protected_distance', 'graph_bias', 'motion_weight',
                     'manipulability_weight', 'closing_weight'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')

    def retain(self, clearance, safety_margin, graph_offsets=None):
        # Use the same arithmetic as the legacy hinge at the activation boundary.
        active = (1.0 - clearance * (1.0 / safety_margin)) > 0
        if self.mode == 'gnn' and graph_offsets is not None:
            protected = clearance <= self.protected_distance
            effective = (1.0 - (clearance + graph_offsets) * (1.0 / safety_margin)) > 0
            active = active & (protected | effective)
        return active | torch.isnan(clearance)


class NeighborDistanceGNN(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.graph_scale = config.graph_scale
        self.readout_weight = torch.nn.Parameter(torch.tensor(
            [[-config.motion_weight, -config.manipulability_weight, -config.closing_weight]]))
        self.readout_bias = torch.nn.Parameter(torch.tensor([float(config.graph_bias)]))

    def forward(self, paths, manipulability):
        """One message-passing layer over published EE trajectories, in metres.

        Index 0 is the local robot. Inputs are [robot, time, xyz] and [robot].
        The message weights are explicit ablation parameters.
        """
        valid = torch.isfinite(paths).all(dim=(1, 2)) & torch.isfinite(manipulability)
        paths = torch.where(valid[:, None, None], paths, 0.0)
        manipulability = torch.where(valid, manipulability, 0.0)
        displacement = torch.linalg.vector_norm(paths.diff(dim=1), dim=-1).sum(dim=1)
        features = torch.stack((displacement / self.graph_scale,
                                1.0 - manipulability.clamp(0, 1)), dim=-1)
        positions = paths[:, 0]
        edges = torch.exp(-torch.cdist(positions, positions) / self.graph_scale)
        self_edges = torch.eye(len(paths), device=paths.device, dtype=torch.bool)
        edges = edges.masked_fill(self_edges | ~valid[None, :], 0)
        messages = (edges @ features) / edges.sum(dim=1, keepdim=True).clamp_min(1e-6)
        embedding = (features + messages) * 0.5
        edge_features = (embedding[0] + embedding[1:]) * 0.5
        relative = paths[1:] - paths[0]
        distances = torch.linalg.vector_norm(relative, dim=-1)
        closing = (distances[:, 0] - distances.amin(dim=1)) / self.graph_scale
        features = torch.cat((edge_features, closing[:, None]), dim=1)
        offset = self.graph_scale * torch.nn.functional.linear(
            features, self.readout_weight, self.readout_bias).squeeze(-1)
        return torch.where(valid[0] & valid[1:] & torch.isfinite(offset), offset, 0.0)


def neighbor_clearances(surface_distances, sphere_owners, neighbor_count, uniform_sphere_count):
    """Reduce [rollout, time, own_sphere, other_sphere, 1] by robot and time."""
    tracked_spheres = surface_distances[..., :sphere_owners.numel(), 0]
    by_sphere = tracked_spheres.amin(dim=2)
    if uniform_sphere_count:
        return by_sphere.unflatten(-1, (neighbor_count, uniform_sphere_count)).amin(dim=-1)
    distances = by_sphere.new_full((*by_sphere.shape[:2], neighbor_count), torch.inf)
    return distances.scatter_reduce_(2, sphere_owners.expand_as(by_sphere), by_sphere,
                                     reduce='amin', include_self=True)


@torch.no_grad()
def translational_manipulability(forward_position, joints, epsilon=1e-3):
    """Normalized translational Yoshikawa index from batched central differences."""
    delta = epsilon * torch.eye(joints.shape[-1], device=joints.device, dtype=joints.dtype)
    samples = torch.cat((joints + delta, joints - delta))
    plus, minus = forward_position(samples).chunk(2)
    jacobian = ((plus - minus) / (2 * epsilon)).T
    # Normalize by the maximum sqrt(det(J J^T)) at fixed Frobenius norm.
    gram = jacobian @ jacobian.T
    scale = gram.diagonal().mean().clamp_min(1e-8)
    gram = gram / scale
    determinant = torch.dot(gram[0], torch.linalg.cross(gram[1], gram[2]))
    return determinant.clamp(0, 1).sqrt()

"""Full sphere distances with fused reduction and exact-distance penalty gating."""

import torch
import warp as wp


@wp.kernel(enable_backward=False)
def _sphere_minima(
    own: wp.array3d(dtype=wp.vec3), others: wp.array2d(dtype=wp.vec3),
    radius_sums: wp.array2d(dtype=wp.float32),
    starts: wp.array(dtype=wp.int32), ends: wp.array(dtype=wp.int32),
    minimum: wp.array4d(dtype=wp.float32),
):
    rollout, step, neighbor, own_sphere = wp.tid()
    center = own[rollout, step, own_sphere]
    distance = float(wp.inf)
    for sphere in range(starts[neighbor], ends[neighbor]):
        gap = wp.length(center - others[step, sphere]) - radius_sums[own_sphere, sphere]
        if wp.isnan(gap):
            distance = gap
            break
        distance = wp.min(distance, gap)
    minimum[rollout, step, neighbor, own_sphere] = distance


@wp.kernel(enable_backward=False)
def _near_penalties(
    distances: wp.array3d(dtype=wp.float32), weights: wp.array(dtype=wp.float32),
    included: wp.array(dtype=wp.bool), margin: wp.float32, inv_margin: wp.float32,
    output: wp.array2d(dtype=wp.float32),
):
    rollout, step = wp.tid()
    total = float(0.0)
    for neighbor in range(distances.shape[2]):
        if included[neighbor]:
            gap = distances[rollout, step, neighbor]
            weight = weights[neighbor]
            if wp.isnan(gap):
                total = gap
                break
            if gap < margin or not wp.isfinite(weight):
                penalty = wp.max(1.0 - wp.max(gap, 0.0) * inv_margin, 0.0)
                total += penalty * weight
    output[rollout, step] = total


class FusedNeighborDistance:
    def __init__(self, starts, ends, rollouts, steps, own_spheres, device):
        wp.init()
        self.starts = wp.from_torch(torch.tensor(starts, device=device, dtype=torch.int32))
        self.ends = wp.from_torch(torch.tensor(ends, device=device, dtype=torch.int32))
        self.minimum = torch.empty((rollouts, steps, len(starts), own_spheres), device=device)
        self.all_neighbors = torch.ones(len(starts), device=device, dtype=torch.bool)
        self.sphere_pair_count = rollouts * steps * own_spheres * sum(
            end - start for start, end in zip(starts, ends))

    def clearances(self, own, others, radius_sums):
        stream = wp.stream_from_torch(own.device) if own.is_cuda else None
        wp.launch(_sphere_minima, dim=self.minimum.shape,
                  inputs=[wp.from_torch(own, dtype=wp.vec3), wp.from_torch(others, dtype=wp.vec3),
                          wp.from_torch(radius_sums), self.starts, self.ends],
                  outputs=[wp.from_torch(self.minimum)], device=self.starts.device, stream=stream)
        return self.minimum.amin(dim=-1)

    def near_penalties(self, clearances, weights, included, margin, output):
        stream = wp.stream_from_torch(clearances.device) if clearances.is_cuda else None
        wp.launch(_near_penalties, dim=output.shape,
                  inputs=[wp.from_torch(clearances), wp.from_torch(weights),
                          wp.from_torch(included, dtype=wp.bool), margin, 1.0 / margin],
                  outputs=[wp.from_torch(output)], device=self.starts.device, stream=stream)

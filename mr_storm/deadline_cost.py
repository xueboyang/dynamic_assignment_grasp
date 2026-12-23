"""Time-to-grasp weighting of the native MPPI pose cost."""
import numpy as np


def deadline_weights(node_times, remaining_s, descent_duration, urgency_gain, deadline_gain):
    """Increase tracking pressure near and after the scheduled grasp time."""
    # Node zero is the measured state and cannot be changed by sampled actions.
    urgency = np.clip(1.0 - remaining_s / descent_duration, 0.0, 1.0)
    progress = np.clip(node_times / max(remaining_s, node_times[1]), 0.0, 1.0)
    weights = 1.0 + urgency_gain * urgency + deadline_gain * progress**2
    weights[0] = 1.0
    return weights


class DescentTimeWeights:
    """Prepare one fixed-size weight vector per MPC call."""

    def __init__(self, tensor_args, traj_dt, descent_duration, urgency_gain, deadline_gain):
        self.tensor_args = tensor_args
        # The acceleration rollout stores the measured state at index zero
        # and integrates dt[1] ... dt[H-1] for all subsequent states.
        self.node_times = np.r_[0., np.cumsum(np.asarray(traj_dt, dtype=float)[1:])]
        self.descent_duration = descent_duration
        self.urgency_gain = urgency_gain
        self.deadline_gain = deadline_gain
        self.deadline_weights = None

    def set_remaining_time(self, remaining_s):
        if remaining_s is None:
            self.deadline_weights = None
            return None
        weights = deadline_weights(self.node_times, remaining_s, self.descent_duration,
                                   self.urgency_gain, self.deadline_gain)
        self.deadline_weights = self.tensor_args.to_device(weights).view(1, -1)
        index = int(np.searchsorted(self.node_times, max(remaining_s, self.node_times[1])-1e-7,
                                    side='left'))
        return dict(deadline_node_index=index if index < len(self.node_times) else None,
                    rollout_horizon_s=float(self.node_times[-1]),
                    deadline_pose_weight_max=float(weights.max()))

    def apply(self, cost):
        if self.deadline_weights is None:
            return cost
        if cost.shape[-1] != self.deadline_weights.shape[-1]:
            raise RuntimeError('MPPI pose cost horizon differs from the descent deadline horizon')
        return cost * self.deadline_weights

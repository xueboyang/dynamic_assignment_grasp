"""Physical pick-and-place goals and completion checks."""
from dataclasses import dataclass
import numpy as np


@dataclass
class PlacementState:
    lift_goal: np.ndarray
    release_goal: np.ndarray
    baseline_z: float
    phase: str = 'lift'
    release_started_at: float | None = None
    lifted: bool = False
    pre_place_goal: np.ndarray | None = None
    pre_place_reached: bool = False


def _placement_rotations(base_rotation, reference_rotation=None):
    """Return 90-degree Z-symmetric downward orientations, closest to reference first."""
    candidates = []
    for k in range(4):
        angle = k * (np.pi / 2.)
        c, s = np.cos(angle), np.sin(angle)
        rz = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
        candidates.append(rz @ base_rotation)
    if reference_rotation is not None:
        candidates.sort(key=lambda r: float(np.arccos(np.clip((np.trace(r.T @ reference_rotation) - 1.) / 2., -1., 1.))))
    return candidates


def release_goal(model, zone, objects, object_id, reference_rotation=None):
    """Select an unoccupied receiving slot with orientation closest to the grasp pose."""
    rotations = _placement_rotations(model.home[:3, :3], reference_rotation)
    for slot in zone['slots']:
        if any(key != object_id and np.linalg.norm(pose.position[:2]-slot[:2]) < .075
               and pose.position[2] < zone['surface_z_m']+.15 for key, pose in objects.items()):
            continue
        for rot in rotations:
            goal = np.eye(4)
            goal[:3, :3] = rot
            goal[:3, 3] = slot
            try:
                model.ik(goal, model.q_ref)
            except ValueError:
                continue
            return goal
    return None


def pre_place_goal(drop_goal, zone, clearance_m=.18):
    """Hover pose directly above the release slot to prevent low-altitude sweeping."""
    hover = drop_goal.copy()
    hover[2, 3] = max(float(drop_goal[2, 3]) + .08, float(zone['surface_z_m']) + clearance_m)
    return hover


def on_platform(observation, zone, slot):
    if observation is None:
        return False
    position = observation.pose.position
    center = np.asarray(zone['center'], dtype=float)
    half = np.asarray(zone['size'], dtype=float) / 2.
    # A 50 mm cube must be supported on the platform near the selected slot and nearly at rest.
    return (np.linalg.norm(position[:2]-slot[:2]) <= .070
            and abs(position[0]-center[0]) <= half[0]
            and abs(position[1]-center[1]) <= half[1]
            and abs(position[2]-(zone['surface_z_m']+.025)) <= .025
            and np.linalg.norm(observation.velocity) <= .05)

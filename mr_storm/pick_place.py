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


def release_goal(model, zone, objects, object_id):
    """Select an unoccupied receiving slot, using the calibrated home rotation."""
    for slot in zone['slots']:
        if any(key != object_id and np.linalg.norm(pose.position[:2]-slot[:2]) < .075
               and pose.position[2] < zone['surface_z_m']+.15 for key, pose in objects.items()):
            continue
        goal = model.home.copy()
        goal[:3, 3] = slot
        try:
            model.ik(goal, model.q_ref)
        except ValueError:
            continue
        return goal
    return None


def on_platform(observation, zone, slot):
    if observation is None:
        return False
    position = observation.pose.position
    # A 50 mm cube must be supported near the selected slot and nearly at rest.
    return (np.linalg.norm(position[:2]-slot[:2]) <= .045
            and abs(position[2]-(zone['surface_z_m']+.025)) <= .025
            and np.linalg.norm(observation.velocity) <= .05)

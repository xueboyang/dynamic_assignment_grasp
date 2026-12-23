"""Non-overlapping placement in the conveyor's upstream preparation area."""
import numpy as np

BELT_CENTER = np.array([0.5, 0., 0.15])
BELT_SIZE = np.array([0.36, 1.8, 0.06])
CONVEYOR_DIRECTION = np.array([0., 1., 0.])
BOX_SIZE = np.full(3, 0.05)
PREPARATION_BOUNDS_XY = np.array([
    [BELT_CENTER[0]-BELT_SIZE[0]/2, -0.8],
    [BELT_CENTER[0]+BELT_SIZE[0]/2, -0.3],
])


def sample_object_positions(count=2, seed=None, clearance=0.001, max_attempts=10000):
    """Rejection sampling with full-footprint containment and XY AABB separation.

    Uniform candidate centers cover the preparation area. Orientations stay fixed;
    clearance is a small edge gap, not a prescribed center-to-center distance.
    """
    if not isinstance(count, int) or count < 1:
        raise ValueError('Object count must be a positive integer')
    if not np.isfinite(clearance) or clearance < 0 or max_attempts < 1:
        raise ValueError('Invalid placement clearance or attempt budget')
    lower = PREPARATION_BOUNDS_XY[0]+BOX_SIZE[:2]/2
    upper = PREPARATION_BOUNDS_XY[1]-BOX_SIZE[:2]/2
    rng = np.random.default_rng(seed)
    positions = []
    for _ in range(max_attempts):
        xy = rng.uniform(lower, upper)
        if all(np.any(np.abs(xy-p[:2]) >= BOX_SIZE[:2]+clearance) for p in positions):
            z = BELT_CENTER[2]+BELT_SIZE[2]/2+BOX_SIZE[2]/2+0.002
            positions.append(np.r_[xy, z])
            if len(positions) == count:
                return np.asarray(positions)
    raise ValueError(f'Could not place {count} non-overlapping objects within {max_attempts} attempts')

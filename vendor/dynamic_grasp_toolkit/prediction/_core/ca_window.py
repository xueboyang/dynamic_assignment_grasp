"""Original unconditional full-window quadratic CA numerical kernel."""
import numpy as np
from ..types import MotionPrediction


def fit_ca_window(samples, horizon=1., local_window=.3):
    """Identical unconditional quadratic estimator for both window arms.

    Retains the original quadratic branch's translation and relative-rotation
    equations. Model switching/fit rejection are disabled in BOTH ablation arms.
    """
    samples = list(samples)
    if len(samples) < 5:
        raise ValueError('At least five frames required')
    last = samples[-1]
    t = np.array([pose.time-last.time for pose in samples])
    if np.any(np.diff(t) <= 0):
        raise ValueError('Times must increase')
    keep = t >= -local_window-1e-9
    if np.count_nonzero(keep) < 5 or np.ptp(t[keep]) < .05:
        keep = np.ones(len(t), dtype=bool)
    if np.ptp(t[keep]) < .05:
        raise ValueError('Observation span too short')
    t = t[keep]
    xyz = np.array([p.position for p in samples])[keep]
    rv = np.array([(p.rotation*last.rotation.inv()).as_rotvec() for p in samples])[keep]
    design = np.column_stack((np.ones_like(t), t, .5*t*t))
    coefficients = np.linalg.lstsq(design, xyz, rcond=None)[0]
    omega, alpha = np.linalg.lstsq(np.column_stack((t, .5*t*t)), rv, rcond=None)[0]
    residual = float(np.sqrt(np.mean((design@coefficients-xyz)**2)))
    return MotionPrediction(last.time, horizon, tuple(map(tuple, coefficients)), tuple(last.quaternion),
                            tuple(omega), tuple(alpha), 'CONSTANT_ACCELERATION_WINDOW', residual)

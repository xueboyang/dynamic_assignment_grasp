"""WORLD metres, seconds, wxyz quaternions; copied validated data types."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class Pose:
    time: float
    position: np.ndarray
    quaternion: np.ndarray  # wxyz, world frame

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float).copy()
        self.quaternion = np.asarray(self.quaternion, dtype=float).copy()
        if (self.position.shape != (3,) or self.quaternion.shape != (4,)
                or not np.isfinite(self.time)
                or not np.all(np.isfinite(self.position))
                or not np.all(np.isfinite(self.quaternion))
                or np.linalg.norm(self.quaternion) < 1e-10):
            raise ValueError("Invalid timestamp or pose")
        self.quaternion /= np.linalg.norm(self.quaternion)

    @property
    def rotation(self):
        return Rotation.from_quat(self.quaternion[[1, 2, 3, 0]])


@dataclass(frozen=True)
class MotionPrediction:
    origin_time: float
    horizon: float
    coefficients: tuple
    quaternion: tuple
    omega: tuple
    angular_acceleration: tuple = (0., 0., 0.)
    motion_model: str = 'CONSTANT_VELOCITY'
    fit_residual: float = 0.

    def predict(self, time: float) -> Pose:
        dt = time-self.origin_time
        if not np.isfinite(dt) or dt < -1e-9 or dt > self.horizon+1e-9:
            raise ValueError('Time outside prediction window')
        p = np.array([1., dt, .5*dt*dt]) @ np.asarray(self.coefficients)
        rv = np.asarray(self.omega)*dt + .5*np.asarray(self.angular_acceleration)*dt*dt
        r = Rotation.from_rotvec(rv) * Rotation.from_quat(np.asarray(self.quaternion)[[1, 2, 3, 0]])
        return Pose(time, p, r.as_quat()[[3, 0, 1, 2]])

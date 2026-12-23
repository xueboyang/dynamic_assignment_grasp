from dataclasses import dataclass, field
from typing import Any
import numpy as np
from dynamic_grasp_toolkit import Pose


@dataclass(frozen=True)
class ObjectObservation:
    pose: Pose
    velocity: tuple[float, float, float]
    orientation_source: str = 'measured_wxyz'


@dataclass(frozen=True)
class ObservationFrame:
    frame: int
    time: float
    raw_time: float
    objects: dict[str, ObjectObservation]


@dataclass(frozen=True)
class TimeWindow:
    start: float
    end: float

    def contains(self, time, eps=1e-6):
        return self.start-eps <= time <= self.end+eps


@dataclass(frozen=True, eq=False)
class ObjectPoseSequence:
    """Completed AR output: time, object XYZ and object wxyz, never a predictor.

    All numerical integration is finished before construction. Downstream reads
    can only select saved nodes; an unknown time raises instead of extrapolating.
    """
    origin_time: float
    horizon: float
    times: np.ndarray
    positions: np.ndarray
    quaternions: np.ndarray

    def __post_init__(self):
        times = np.array(self.times, dtype=float, copy=True)
        positions = np.array(self.positions, dtype=float, copy=True)
        quaternions = np.array(self.quaternions, dtype=float, copy=True)
        if (not np.isfinite(self.origin_time) or not np.isfinite(self.horizon) or self.horizon <= 0
                or times.ndim != 1 or positions.shape != (len(times), 3) or quaternions.shape != (len(times), 4)
                or not np.all(np.isfinite(times)) or not np.all(np.isfinite(positions))
                or not np.all(np.isfinite(quaternions)) or np.any(np.diff(times) <= 0)
                or np.any(times < self.origin_time-1e-9) or np.any(times > self.origin_time+self.horizon+1e-9)):
            raise ValueError('Invalid completed object-pose sequence')
        norms = np.linalg.norm(quaternions, axis=1)
        if np.any(norms < 1e-10):
            raise ValueError('Invalid object orientation quaternion')
        quaternions /= norms[:, None]
        for name, array in [('times', times), ('positions', positions), ('quaternions', quaternions)]:
            array.setflags(write=False)
            object.__setattr__(self, name, array)

    def _indices(self, times):
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)):
            raise ValueError('Read times must be a finite vector')
        if not times.size:
            return np.empty(0, dtype=int)
        if not self.times.size:
            raise ValueError('No saved object-pose nodes')
        right = np.clip(np.searchsorted(self.times, times), 0, len(self.times)-1)
        left = np.maximum(right-1, 0)
        indices = np.where(np.abs(self.times[left]-times) < np.abs(self.times[right]-times), left, right)
        if np.any(np.abs(self.times[indices]-times) > 1e-9):
            raise ValueError('Time not prepared in the AR stage; downstream modules cannot predict new object poses')
        return indices

    def predict_positions(self, times):
        """Compatibility name: lookup only, with no motion calculation."""
        return self.positions[self._indices(times)]

    def has_time(self, time):
        """Check whether an observation or scheduled grasp has a saved node."""
        index = int(np.searchsorted(self.times, time))
        return ((index < len(self.times) and abs(self.times[index]-time) <= 1e-9)
                or (index > 0 and abs(self.times[index-1]-time) <= 1e-9))

    def pose_at(self, time):
        index = self._indices([float(time)])[0]
        return Pose(float(time), self.positions[index], self.quaternions[index])

    def arrays_at(self, times):
        """Read several saved object poses without constructing Pose objects."""
        indices = self._indices(times)
        return self.positions[indices], self.quaternions[indices]

    def predict(self, time):
        """Compatibility alias for reading an already computed object pose."""
        return self.pose_at(time)

    def subset(self, times):
        times = np.asarray(times, dtype=float)
        if np.array_equal(times, self.times):
            return self
        indices = self._indices(times)
        return ObjectPoseSequence(self.origin_time, self.horizon, times, self.positions[indices], self.quaternions[indices])

    def sample(self, step=.1, *, include_origin=False):
        if not np.isfinite(step) or step <= 0:
            raise ValueError('Sampling step must be positive and finite')
        offsets = np.r_[np.arange(step, self.horizon-1e-10, step), self.horizon]
        if include_origin:
            offsets = np.r_[0., offsets]
        return [self.pose_at(self.origin_time+float(t)) for t in offsets]

    def __len__(self):
        return len(self.times)

    def __iter__(self):
        return (Pose(float(t), p, q) for t, p, q in zip(self.times, self.positions, self.quaternions))

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [Pose(float(t), p, q) for t, p, q in zip(self.times[index], self.positions[index], self.quaternions[index])]
        return Pose(float(self.times[index]), self.positions[index], self.quaternions[index])


class PredictionSamples:
    """Read-only batch XYZ for windows; full poses are explicitly lazy.

    Iteration/indexing retains the previous sequence-of-Pose API for diagnostic
    consumers. Geometry uses .times/.positions and never requests orientation.
    """
    def __init__(self, times, positions, forecast):
        self.times = np.array(times, dtype=float, copy=True)
        self.positions = np.array(positions, dtype=float, copy=True)
        if (self.times.ndim != 1 or self.positions.shape != (len(self.times), 3)
                or not np.all(np.isfinite(self.times)) or not np.all(np.isfinite(self.positions))):
            raise ValueError('Prediction sample shapes must be (N,) and (N,3)')
        self.times.setflags(write=False); self.positions.setflags(write=False)
        self.forecast = forecast

    def __len__(self):
        return len(self.times)

    def __iter__(self):
        return (self.forecast.predict(float(time)) for time in self.times)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.forecast.predict(float(time)) for time in self.times[index]]
        return self.forecast.predict(float(self.times[index]))


@dataclass
class Task:
    task_id: str
    robot_id: str
    object_id: str
    start_time: float
    grasp_time: float
    finish_time: float
    reserved_until: float
    window: TimeWindow
    status: str = 'PLANNED'
    grasp_checked: bool = False
    grasp_confirmed: bool = False
    failure_reason: str | None = None
    approach_reached: bool = False
    descent_started: bool = False
    close_started_at: float | None = None
    placement_confirmed: bool = False


@dataclass
class StepResult:
    time: float
    reasons: list[str] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    packet: dict[str, Any] | None = None
    windows: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    completed: bool = False
    prediction_ms: float = 0.
    allocation_ms: float = 0.
    tcp_ms: float = 0.
    trajectory_ms: float = 0.
    object_prediction_ms: float = 0.
    reachability_ms: float = 0.
    window_maintenance_ms: float = 0.
    model_update_ms: float = 0.
    deviation_ms: float = 0.
    task_check_ms: float = 0.
    solver_ms: float = 0.

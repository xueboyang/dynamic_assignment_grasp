"""One independent predictor instance per tracked object; timestamps are absolute."""
from abc import ABC, abstractmethod
import numpy as np

from .types import Pose


class NotReadyError(ValueError):
    """Not enough real observations to produce a forecast yet."""


class PoseForecast:
    """Detached forecast; later updates of its predictor cannot change it.

    Some numerical kernels lazily cache the forecast. Use one owner/thread per
    forecast or provide external synchronization when querying concurrently.
    """
    def __init__(self, kernel):
        self._kernel = kernel
        self.origin_time = float(kernel.origin_time)
        self.horizon = float(kernel.horizon)
        self._pose_cache = {}

    def predict(self, time: float) -> Pose:
        time = float(time)
        cached = self._pose_cache.get(time)
        if cached is not None:
            # Pose is mutable: never return the internal cached arrays to a caller.
            return Pose(time, cached[0], cached[1])
        pose = self._kernel.predict(time)
        position, quaternion = pose.position.copy(), pose.quaternion.copy()
        position.setflags(write=False); quaternion.setflags(write=False)
        self._pose_cache[time] = (position, quaternion)
        return pose

    def predict_positions(self, times):
        """Batch XYZ for geometric consumers; AR kernels avoid pose generation."""
        times = np.asarray(times, dtype=float)
        elapsed = times-self.origin_time
        if (times.ndim != 1 or not np.all(np.isfinite(elapsed))
                or np.any(elapsed < -1e-9) or np.any(elapsed > self.horizon+1e-9)):
            raise ValueError('Position query times must be a finite vector inside the forecast horizon')
        if not times.size:
            return np.empty((0, 3))
        method = getattr(self._kernel, 'predict_positions', None)
        if method is not None:
            return method(times)
        # Compatibility with non-AR kernels; both runtime AR methods have native
        # position-only implementations, so this branch is not their hot path.
        return np.array([self.predict(float(time)).position for time in times])

    def predict_pose_arrays(self, times):
        """Eagerly produce (XYZ[N,3], quaternion_wxyz[N,4]) in one stage."""
        times = np.asarray(times, dtype=float)
        elapsed = times-self.origin_time
        if (times.ndim != 1 or not np.all(np.isfinite(elapsed))
                or np.any(elapsed < -1e-9) or np.any(elapsed > self.horizon+1e-9)):
            raise ValueError('Pose query times must be a finite vector inside the forecast horizon')
        if not times.size:
            return np.empty((0, 3)), np.empty((0, 4))
        method = getattr(self._kernel, 'predict_pose_arrays', None)
        if method is not None:
            return method(times)
        poses = [self.predict(float(time)) for time in times]
        return np.array([pose.position for pose in poses]), np.array([pose.quaternion for pose in poses])

    def sample(self, step=.1, *, include_origin=False):
        """Future samples at step, ..., horizon; always include the endpoint."""
        if not np.isfinite(step) or step <= 0:
            raise ValueError('Sampling step must be positive and finite')
        offsets = np.r_[np.arange(step, self.horizon-1e-10, step), self.horizon]
        if include_origin:
            offsets = np.r_[0., offsets]
        return [self.predict(self.origin_time+float(offset)) for offset in offsets]


class BasePredictor(ABC):
    def __init__(self, warmup_duration=1.):
        if not np.isfinite(warmup_duration) or warmup_duration <= 0:
            raise ValueError('Warmup duration must be positive and finite')
        self.warmup_duration = float(warmup_duration)
        self.first_time = self.last_time = None
        self.update_count = 0

    def update(self, observation: Pose):
        if not isinstance(observation, Pose):
            raise TypeError('Pass dynamic_grasp_toolkit.Pose; use observe() for raw arrays')
        if self.last_time is not None and observation.time <= self.last_time:
            raise ValueError('Each real observation must have a new increasing timestamp')
        # Keep caller-owned arrays/Pose mutations from changing stored history.
        current = Pose(observation.time, observation.position, observation.quaternion)
        self._update(current)
        if self.first_time is None:
            self.first_time = current.time
        self.last_time = current.time
        self.last_pose = current
        self.update_count += 1

    def observe(self, time, position, quaternion):
        self.update(Pose(time, position, quaternion))

    def update_many(self, observations):
        """Process a batch in chronological order; never reset between batches."""
        for observation in observations:
            self.update(observation)

    @property
    def ready(self):
        return bool(self.first_time is not None
                and self.last_time-self.first_time >= self.warmup_duration-1e-9
                and self._algorithm_ready())

    def snapshot(self, horizon=1.):
        if not np.isfinite(horizon) or horizon <= 0:
            raise ValueError('Forecast horizon must be positive and finite')
        if not self.ready:
            raise NotReadyError('Accumulate enough real observations before snapshot(); check predictor.ready')
        return PoseForecast(self._snapshot(float(horizon)))

    def reset(self):
        """Explicitly start a new track; ordinary window refresh does not reset."""
        self.first_time = self.last_time = None
        self.update_count = 0
        self._build()

    def diagnostics(self):
        return dict(method=self.method, real_observation_updates=self.update_count,
                    first_observation_time=self.first_time, last_observation_time=self.last_time,
                    ready=self.ready)

    @abstractmethod
    def _build(self): ...

    @abstractmethod
    def _update(self, pose): ...

    @abstractmethod
    def _snapshot(self, horizon): ...

    def _algorithm_ready(self):
        return True

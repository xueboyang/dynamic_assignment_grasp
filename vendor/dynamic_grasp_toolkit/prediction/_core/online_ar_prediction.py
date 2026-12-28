"""Low-order online AR/RLS pose-increment predictor, without offline training."""
from collections import deque
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

from ..types import Pose


@dataclass(frozen=True)
class OnlineARConfig:
    order: int = 2
    model_step: float = .1
    forgetting_time: Optional[float] = 3.  # None means ordinary RLS, lambda=1
    prior_covariance: float = 1000.
    translation_rate_scale: float = .1
    rotation_rate_scale: float = .3
    rls_update_interval: Optional[float] = None  # None preserves updating on every observation
    max_covariance_factor: Optional[float] = 1.0  # Caps max eigenvalue of P at factor * prior_covariance
    huber_delta: Optional[float] = .35  # Normalized innovation threshold for Huber-weighted RLS
    spectral_radius_cap: float = .92  # Strict Schur stability radius cap |r| <= spectral_radius_cap

    def __post_init__(self):
        if self.order not in (2, 4):
            raise ValueError('AR order must be 2 or 4')
        optional_positive = ('forgetting_time', 'rls_update_interval', 'max_covariance_factor', 'huber_delta')
        if any(not np.isfinite(v) or v <= 0 for k, v in vars(self).items()
               if k != 'order' and not (k in optional_positive and v is None)):
            raise ValueError('AR configuration must be positive and finite')
        if self.spectral_radius_cap > 1.:
            raise ValueError('spectral_radius_cap must be in (0, 1]')


class RLSUpdateClock:
    """Schedule parameter updates independently of observation and AR spacing."""
    def __init__(self, interval, origin=None):
        if interval is not None and (not np.isfinite(interval) or interval <= 0):
            raise ValueError('RLS update interval must be positive and finite')
        if origin is not None and not np.isfinite(origin):
            raise ValueError('RLS update origin must be finite')
        self.interval, self.origin = interval, origin
        self.times, self.elapsed = [], []

    def observe(self, time):
        if self.origin is None:
            self.origin = time

    def take(self, time, observation_dt):
        if self.interval is None:
            elapsed = observation_dt
        else:
            ratio = self.interval/observation_dt
            if ratio < 1.-1e-8 or abs(ratio-round(ratio)) > 1e-7:
                raise ValueError('RLS interval must be an integer multiple of the observation interval')
            phase = (time-self.origin)/self.interval
            if abs(phase-round(phase)) > 1e-7:
                return None
            # Preserve the original first-update arithmetic when using every frame.
            elapsed = (time-self.times[-1] if self.times else
                       observation_dt if abs(self.interval-observation_dt) < 1e-8 else self.interval)
        self.times.append(float(time)); self.elapsed.append(float(elapsed))
        return elapsed


@dataclass(frozen=True)
class ARPrediction:
    origin_time: float
    horizon: float
    position: tuple
    quaternion: tuple
    coefficients: tuple
    history: tuple
    config: OnlineARConfig
    stabilized_axes: int
    motion_model: str = 'ONLINE_AR_RLS'

    @cached_property
    def _kinematics(self):
        """One AR pass: cache positions/rates without constructing rotations."""
        step = self.config.model_step
        count = max(1, int(np.ceil(self.horizon/step-1e-12)))
        offsets = np.minimum(np.arange(count+1)*step, self.horizon)
        positions = np.empty((count+1, 3))
        rates = np.empty((count, 6))
        p = np.array(self.position, dtype=float)
        positions[0] = p
        history = np.array(self.history)
        coefficients = np.array(self.coefficients)
        scales = np.r_[np.full(3, self.config.translation_rate_scale),
                       np.full(3, self.config.rotation_rate_scale)]
        for index in range(count):
            normalized = history/scales
            rate = (np.sum(coefficients[:, :-1]*normalized.T, axis=1)+coefficients[:, -1])*scales
            rates[index] = rate
            dt = offsets[index+1]-offsets[index]
            p += rate[:3]*dt
            positions[index+1] = p
            history = np.vstack((rate, history[:-1]))
        for array in (offsets, positions, rates):
            array.setflags(write=False)
        return offsets, positions, rates

    @cached_property
    def _rotation_cache(self):
        return [Rotation.from_quat(np.array(self.quaternion)[[1, 2, 3, 0]])]

    def _rotation_at(self, index):
        offsets, _, rates = self._kinematics
        rotations = self._rotation_cache
        while len(rotations) <= index:
            segment = len(rotations)-1
            dt = offsets[segment+1]-offsets[segment]
            rotations.append(Rotation.from_rotvec(rates[segment, 3:]*dt)*rotations[-1])
        return rotations[index]

    @cached_property
    def _sequence(self):
        """Full-pose node sequence for explicit diagnostic/legacy consumers."""
        offsets, positions, rates = self._kinematics
        self._rotation_at(len(rates))
        return offsets, positions, tuple(self._rotation_cache), rates

    def predict_positions(self, times):
        """Batch position queries: no Rotation/Pose objects or pose cache."""
        times = np.asarray(times, dtype=float)
        elapsed = times-self.origin_time
        if (times.ndim != 1 or not np.all(np.isfinite(elapsed))
                or np.any(elapsed < -1e-9) or np.any(elapsed > self.horizon+1e-9)):
            raise ValueError('Times outside AR horizon or not a one-dimensional array')
        if not times.size:
            return np.empty((0, 3))
        offsets, positions, rates = self._kinematics
        indices = np.clip(np.floor((elapsed+1e-12)/self.config.model_step).astype(int), 0, len(rates)-1)
        partial = elapsed-offsets[indices]
        result = positions[indices]+rates[indices, :3]*np.maximum(partial, 0.)[:, None]
        at_start = partial <= 1e-12
        at_end = np.abs(elapsed-offsets[indices+1]) <= 1e-12
        result[at_start] = positions[indices[at_start]]
        result[at_end] = positions[indices[at_end]+1]
        return result

    def predict_pose_arrays(self, times):
        """Complete object poses in the AR stage, with batched rotation queries."""
        times = np.asarray(times, dtype=float)
        positions = self.predict_positions(times)
        if not times.size:
            return positions, np.empty((0, 4))
        offsets, _, rates = self._kinematics
        self._rotation_at(len(rates))
        node_quaternions = Rotation.concatenate(self._rotation_cache).as_quat()
        elapsed = times-self.origin_time
        indices = np.clip(np.floor((elapsed+1e-12)/self.config.model_step).astype(int), 0, len(rates)-1)
        partial = elapsed-offsets[indices]
        at_end = np.abs(elapsed-offsets[indices+1]) <= 1e-12
        quaternions = node_quaternions[indices].copy()
        quaternions[at_end] = node_quaternions[indices[at_end]+1]
        inside = (partial > 1e-12)&~at_end
        if np.any(inside):
            increments = Rotation.from_rotvec(rates[indices[inside], 3:]*partial[inside, None])
            starts = Rotation.from_quat(node_quaternions[indices[inside]])
            quaternions[inside] = (increments*starts).as_quat()
        return positions, quaternions[:, [3, 0, 1, 2]]

    def predict(self, time):
        elapsed = time-self.origin_time
        if not np.isfinite(elapsed) or elapsed < -1e-9 or elapsed > self.horizon+1e-9:
            raise ValueError('Time outside AR horizon')
        offsets, positions, rates = self._kinematics
        # Preserve the old tolerance at the origin and AR interval boundaries.
        index = min(max(0, int(np.floor((elapsed+1e-12)/self.config.model_step))), len(rates)-1)
        partial = elapsed-offsets[index]
        if abs(elapsed-offsets[index+1]) <= 1e-12:
            p, r = positions[index+1], self._rotation_at(index+1)
        elif partial <= 1e-12:
            p, r = positions[index], self._rotation_at(index)
        else:
            p = positions[index]+rates[index, :3]*partial
            r = Rotation.from_rotvec(rates[index, 3:]*partial)*self._rotation_at(index)
        return Pose(time, p, r.as_quat()[[3, 0, 1, 2]])


class OnlineARPosePredictor:
    def __init__(self, config=None):
        self.config = config or OnlineARConfig()
        self.samples = deque()
        self.update_count = self.parameter_updates = 0
        self.reset_count = 0
        self._stride = None
        self.rls_clock = RLSUpdateClock(self.config.rls_update_interval)
        self._initialize_parameters()

    def _initialize_parameters(self):
        self._theta = np.zeros((6, self.config.order+1))
        if self.config.spectral_radius_cap >= 1.:
            self._theta[:, 0] = 1.  # Legacy unit-root CV prior
        self._covariance = np.repeat((np.eye(self.config.order+1)*self.config.prior_covariance)[None], 6, axis=0)

    def reset_parameters(self):
        """Clear learned coefficients/P while retaining the AR input history."""
        self._initialize_parameters()
        self.reset_count += 1

    def _rate(self, lag):
        end = self.samples[-1-lag*self._stride]
        start = self.samples[-1-(lag+1)*self._stride]
        dt = end.time-start.time
        return np.r_[(end.position-start.position)/dt,
                     (end.rotation*start.rotation.inv()).as_rotvec()/dt]

    def update(self, pose):
        if self.samples and pose.time <= self.samples[-1].time:
            raise ValueError('Each real AR observation must be new')
        self.rls_clock.observe(pose.time)
        if self.samples:
            dt = pose.time-self.samples[-1].time
            if self._stride is None:
                self._stride = round(self.config.model_step/dt)
            if self._stride < 1 or abs(dt*self._stride-self.config.model_step) > 1e-8:
                raise ValueError('AR requires regular sampling dividing model_step')
        self.samples.append(Pose(pose.time, pose.position, pose.quaternion))
        self.update_count += 1
        if self._stride is None:
            return
        needed = (self.config.order+1)*self._stride+1
        while len(self.samples) > needed:
            self.samples.popleft()
        if len(self.samples) < needed:
            return
        elapsed = self.rls_clock.take(pose.time, dt)
        if elapsed is None:
            return
        rates = np.array([self._rate(i) for i in range(self.config.order+1)])
        scales = np.r_[np.full(3, self.config.translation_rate_scale),
                       np.full(3, self.config.rotation_rate_scale)]
        forgetting = 1. if self.config.forgetting_time is None else np.exp(-elapsed/self.config.forgetting_time)
        max_cov = (None if self.config.max_covariance_factor is None
                   else self.config.prior_covariance*self.config.max_covariance_factor)
        huber_delta = self.config.huber_delta
        for axis in range(6):
            feature = np.r_[rates[1:, axis]/scales[axis], 1.]
            target = rates[0, axis]/scales[axis]
            covariance = self._covariance[axis]
            innovation = target-feature@self._theta[axis]
            weight = (1. if (huber_delta is None or abs(innovation) <= huber_delta)
                      else huber_delta/abs(innovation))
            gain = covariance@feature/(forgetting/weight+feature@covariance@feature)
            self._theta[axis] += gain*innovation
            covariance = (covariance-np.outer(gain, feature)@covariance)/forgetting
            covariance = .5*(covariance+covariance.T)
            if max_cov is not None:
                eigvals, eigvecs = np.linalg.eigh(covariance)
                if np.max(eigvals) > max_cov:
                    eigvals = np.minimum(eigvals, max_cov)
                    covariance = (eigvecs*eigvals)@eigvecs.T
                    covariance = .5*(covariance+covariance.T)
            self._covariance[axis] = covariance
        self.parameter_updates += 1

    def snapshot(self, horizon=1.):
        if not self.parameter_updates:
            raise ValueError('Insufficient real observations for AR')
        coefficients = self._theta.copy()
        rho_cap = self.config.spectral_radius_cap
        stabilized = 0
        for axis in range(6):
            roots = np.roots(np.r_[1., -coefficients[axis, :-1]])
            orig_abs = np.abs(roots)
            outside = orig_abs > rho_cap+1e-10
            if np.any(outside):
                old_sum = float(np.sum(coefficients[axis, :-1]))
                roots[outside] = roots[outside]/orig_abs[outside]*rho_cap
                new_ar = -np.poly(roots).real[1:]
                # Preserve exact steady-state velocity when shrinking a stable/CV root inside rho_cap.
                if old_sum < 1.-1e-6 and float(np.max(orig_abs)) <= 1.+1e-6:
                    u_bar = coefficients[axis, -1]/(1.-old_sum)
                    coefficients[axis, -1] = u_bar*(1.-float(np.sum(new_ar)))
                coefficients[axis, :-1] = new_ar
                stabilized += 1
        last = self.samples[-1]
        return ARPrediction(last.time, horizon, tuple(last.position), tuple(last.quaternion),
            tuple(map(tuple, coefficients)), tuple(map(tuple, [self._rate(i) for i in range(self.config.order)])),
            self.config, stabilized)

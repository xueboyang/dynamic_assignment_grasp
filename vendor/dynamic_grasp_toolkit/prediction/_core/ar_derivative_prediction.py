"""Controlled AR velocity/acceleration targets with explicit interpolation.

All new arms share a causal cubic derivative estimator. Velocity ZOH gives C0
position in general; acceleration ZOH gives C1; acceleration FOH gives C2.
Continuity statements concern one frozen forecast, not replanning boundaries.
"""
from collections import deque
from functools import cached_property

import numpy as np
from scipy.spatial.transform import Rotation

from ..types import Pose
from .online_ar_prediction import OnlineARConfig, RLSUpdateClock


class CausalDerivativeEstimator:
    def __init__(self, window=.3):
        self.window = window
        self.samples = deque()
        self.update_count = 0

    def update(self, pose):
        if self.samples and pose.time <= self.samples[-1].time:
            raise ValueError('One derivative update per new observation')
        self.samples.append(Pose(pose.time, pose.position, pose.quaternion))
        self.update_count += 1
        while len(self.samples) > 1 and self.samples[1].time <= pose.time-self.window:
            self.samples.popleft()
        if len(self.samples) < 5 or pose.time-self.samples[0].time < .05:
            return None
        times = np.array([p.time-pose.time for p in self.samples])
        # Cubic observation fit estimates derivatives AT the current endpoint;
        # it is shared by all controlled arms, not a future cubic motion model.
        design = np.column_stack((np.ones_like(times), times, .5*times**2, times**3/6))
        coefficients = np.linalg.lstsq(design, np.array([p.position for p in self.samples]), rcond=None)[0]
        rv = np.array([(p.rotation*pose.rotation.inv()).as_rotvec() for p in self.samples])
        angular = np.linalg.lstsq(design[:, 1:], rv, rcond=None)[0]
        rate = np.r_[coefficients[1], angular[0]]
        acceleration = np.r_[coefficients[2], angular[1]]
        return rate, acceleration


class DerivativeTargetAR:
    """Identical six scalar RLS estimators; only target and unit scale differ."""
    def __init__(self, quantity='velocity', config=None, acceleration_scale_step=None, update_origin=None):
        if quantity not in ('velocity', 'acceleration'):
            raise ValueError('Unknown AR target')
        self.quantity = quantity
        self.config = config or OnlineARConfig()
        scale_step = self.config.model_step if acceleration_scale_step is None else acceleration_scale_step
        if not np.isfinite(scale_step) or scale_step <= 0:
            raise ValueError('Acceleration scale step must be positive and finite')
        self.history = deque()
        self.update_count = self.parameter_updates = 0
        self.reset_count = 0
        self.stride = None
        self.rls_clock = RLSUpdateClock(self.config.rls_update_interval, update_origin)
        self._initialize_parameters()
        self.scales = np.r_[np.full(3, self.config.translation_rate_scale),
                             np.full(3, self.config.rotation_rate_scale)]
        if quantity == 'acceleration':
            # A fixed reference step separates normalization from AR time spacing
            # in step-size ablations; None preserves the original behavior.
            self.scales /= scale_step

    def _initialize_parameters(self):
        self.theta = np.zeros((6, self.config.order+1))
        self.theta[:, 0] = 1.
        self.covariance = np.repeat((np.eye(self.config.order+1)*self.config.prior_covariance)[None], 6, axis=0)

    def reset_parameters(self):
        """Clear parameter memory only; keep identical lag inputs across arms."""
        self._initialize_parameters()
        self.reset_count += 1

    def update(self, time, target):
        if self.history and time <= self.history[-1][0]:
            raise ValueError('One RLS update per new derivative estimate')
        self.rls_clock.observe(time)
        if self.history:
            dt = time-self.history[-1][0]
            if self.stride is None:
                self.stride = round(self.config.model_step/dt)
            if self.stride < 1 or abs(dt*self.stride-self.config.model_step) > 1e-8:
                raise ValueError('Require regular sampling dividing model step')
        self.history.append((time, np.asarray(target, float).copy()))
        self.update_count += 1
        if self.stride is None:
            return
        needed = self.config.order*self.stride+1
        while len(self.history) > needed:
            self.history.popleft()
        if len(self.history) < needed:
            return
        elapsed = self.rls_clock.take(time, dt)
        if elapsed is None:
            return
        values = np.array([self.history[-1-i*self.stride][1] for i in range(self.config.order+1)])
        forgetting = 1. if self.config.forgetting_time is None else np.exp(-elapsed/self.config.forgetting_time)
        for axis in range(6):
            feature = np.r_[values[1:, axis]/self.scales[axis], 1.]
            target = values[0, axis]/self.scales[axis]
            p = self.covariance[axis]
            gain = p@feature/(forgetting+feature@p@feature)
            self.theta[axis] += gain*(target-feature@self.theta[axis])
            p = (p-np.outer(gain, feature)@p)/forgetting
            self.covariance[axis] = .5*(p+p.T)
        self.parameter_updates += 1

    def forecast_nodes(self, horizon=1.):
        if not self.parameter_updates:
            raise ValueError('AR derivative warmup incomplete')
        coefficients = self.theta.copy()
        stabilized = 0
        for axis in range(6):
            roots = np.roots(np.r_[1., -coefficients[axis, :-1]])
            outside = np.abs(roots) > 1.+1e-10
            if np.any(outside):
                roots[outside] /= np.abs(roots[outside])
                coefficients[axis, :-1] = -np.poly(roots).real[1:]
                stabilized += 1
        history = np.array([self.history[-1-i*self.stride][1] for i in range(self.config.order)])
        nodes = []
        for _ in range(int(np.ceil(horizon/self.config.model_step-1e-12))):
            next_value = (np.sum(coefficients[:, :-1]*(history/self.scales).T, axis=1)
                          +coefficients[:, -1])*self.scales
            nodes.append(next_value)
            history = np.vstack((next_value, history[:-1]))
        return np.array(nodes), dict(coefficients=coefficients.tolist(), stabilized_axes=stabilized,
                                     parameter_updates=self.parameter_updates, target=self.quantity)


class DerivativeForecast:
    def __init__(self, pose, rate, acceleration, nodes, quantity, hold, horizon=1., step=.1, integration_step=.005):
        if quantity not in ('velocity', 'acceleration') or hold not in ('zoh', 'linear'):
            raise ValueError('Invalid derivative forecast')
        self.origin_time, self.horizon, self.step = pose.time, horizon, step
        self.quantity, self.hold, self.integration_step = quantity, hold, integration_step
        self.initial_rate = np.asarray(rate).copy()
        self.initial_acceleration = np.asarray(acceleration).copy()
        self.nodes = np.array(nodes).copy()
        self.segments = []
        p, v, a = pose.position.copy(), self.initial_rate.copy(), self.initial_acceleration.copy()
        for node in self.nodes:
            self.segments.append((p.copy(), v.copy(), a.copy(), node.copy()))
            p, v, a = self._segment_state(len(self.segments)-1, step)
        self._initial_quaternion = pose.quaternion.copy()
        self._rotation_times = [0.]
        self._rotations = []

    @cached_property
    def initial_rotation(self):
        return Rotation.from_quat(self._initial_quaternion[[1, 2, 3, 0]])

    @cached_property
    def _translation_segments(self):
        return tuple(np.array([segment[column][:3] for segment in self.segments]) for column in range(4))

    def predict_positions(self, times):
        """Evaluate piecewise translation in a batch without rotation integration."""
        times = np.asarray(times, dtype=float)
        elapsed = times-self.origin_time
        if (times.ndim != 1 or not np.all(np.isfinite(elapsed))
                or np.any(elapsed < -1e-9) or np.any(elapsed > self.horizon+1e-9)):
            raise ValueError('Times outside derivative forecast horizon or not a vector')
        if not times.size:
            return np.empty((0, 3))
        elapsed = np.clip(elapsed, 0., self.horizon)
        indices = np.minimum(np.floor((elapsed+1e-12)/self.step).astype(int), len(self.segments)-1)
        t = (elapsed-indices*self.step)[:, None]
        starts, velocities, accelerations, nodes = (array[indices] for array in self._translation_segments)
        if self.quantity == 'velocity':
            if self.hold == 'zoh':
                return starts+nodes*t
            return starts+velocities*t+.5*((nodes-velocities)/self.step)*t*t
        if self.hold == 'zoh':
            return starts+velocities*t+.5*nodes*t*t
        return starts+velocities*t+.5*accelerations*t*t+((nodes-accelerations)/self.step)*t**3/6

    def predict_pose_arrays(self, times):
        """Materialize full object poses before handing them to other modules."""
        times = np.asarray(times, dtype=float)
        positions = self.predict_positions(times)
        if not times.size:
            return positions, np.empty((0, 4))
        self._rotation(0.)  # Preserve the existing midpoint integration trajectory.
        elapsed = np.clip(times-self.origin_time, 0., self.horizon)
        indices = np.minimum(np.searchsorted(self._rotation_times, elapsed+1e-12, side='right')-1,
                             len(self._rotations)-1)
        starts = np.asarray(self._rotation_times)[indices]
        partial = elapsed-starts
        node_quaternions = Rotation.concatenate(self._rotations).as_quat()
        quaternions = node_quaternions[indices].copy()
        inside = partial > 1e-12
        if np.any(inside):
            midpoint_rates = np.array([self._state(float(t))[1][3:] for t in .5*(starts[inside]+elapsed[inside])])
            increments = Rotation.from_rotvec(midpoint_rates*partial[inside, None])
            quaternions[inside] = (increments*Rotation.from_quat(node_quaternions[indices[inside]])).as_quat()
        return positions, quaternions[:, [3, 0, 1, 2]]

    def _segment_state(self, index, t):
        p, v, a, node = self.segments[index]
        h = self.step
        if self.quantity == 'velocity':
            if self.hold == 'zoh':
                return p+node[:3]*t, node.copy(), np.zeros(6)
            slope = (node-v)/h
            return p+v[:3]*t+.5*slope[:3]*t*t, v+slope*t, slope
        if self.hold == 'zoh':
            return p+v[:3]*t+.5*node[:3]*t*t, v+node*t, node.copy()
        jerk = (node-a)/h
        return (p+v[:3]*t+.5*a[:3]*t*t+jerk[:3]*t**3/6,
                v+a*t+.5*jerk*t*t, a+jerk*t)

    def _state(self, elapsed):
        index = min(int(np.floor((elapsed+1e-12)/self.step)), len(self.segments)-1)
        return self._segment_state(index, elapsed-index*self.step)

    def _rotation(self, elapsed):
        if not self._rotations:
            time, rotation = 0., self.initial_rotation
            self._rotations.append(rotation)
            while time < self.horizon-1e-12:
                dt = min(self.integration_step, self.horizon-time)
                omega = self._state(time+.5*dt)[1][3:]
                rotation = Rotation.from_rotvec(omega*dt)*rotation
                time += dt
                self._rotation_times.append(time)
                self._rotations.append(rotation)
        index = min(int(np.searchsorted(self._rotation_times, elapsed+1e-12, side='right')-1), len(self._rotations)-1)
        start = self._rotation_times[index]
        rotation = self._rotations[index]
        if elapsed-start > 1e-12:
            rotation = Rotation.from_rotvec(self._state(.5*(start+elapsed))[1][3:]*(elapsed-start))*rotation
        return rotation

    def predict(self, time):
        elapsed = time-self.origin_time
        if not np.isfinite(elapsed) or elapsed < -1e-9 or elapsed > self.horizon+1e-9:
            raise ValueError('Time outside derivative forecast horizon')
        elapsed = np.clip(elapsed, 0., self.horizon)
        position, _, _ = self._state(elapsed)
        return Pose(time, position, self._rotation(elapsed).as_quat()[[3, 0, 1, 2]])

    def derivatives(self, time):
        elapsed = time-self.origin_time
        if not np.isfinite(elapsed) or elapsed < -1e-9 or elapsed > self.horizon+1e-9:
            raise ValueError('Time outside derivative forecast horizon')
        _, rate, acceleration = self._state(np.clip(elapsed, 0., self.horizon))
        return rate.copy(), acceleration.copy()

    def smoothness(self):
        jumps = []
        for index in range(len(self.segments)-1):
            left = self._segment_state(index, self.step)
            right = self._segment_state(index+1, 0.)
            jumps.append((np.linalg.norm(left[1][:3]-right[1][:3]),
                          np.linalg.norm(left[2][:3]-right[2][:3]),
                          np.linalg.norm(left[1][3:]-right[1][3:]),
                          np.linalg.norm(left[2][3:]-right[2][3:])))
        maximum = np.max(jumps, axis=0) if jumps else np.zeros(4)
        return dict(max_velocity_jump_mps=float(maximum[0]),
            max_acceleration_jump_mps2=float(maximum[1]) if maximum[0] < 1e-10 else None,
            max_angular_velocity_jump_radps=float(maximum[2]),
            max_angular_acceleration_jump_radps2=float(maximum[3]) if maximum[2] < 1e-10 else None,
            minimum_position_continuity=('C0' if self.quantity == 'velocity' and self.hold == 'zoh'
                else 'C2' if self.quantity == 'acceleration' and self.hold == 'linear' else 'C1'))
